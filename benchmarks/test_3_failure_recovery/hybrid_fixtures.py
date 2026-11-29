"""Controlled subprocess fixtures for hybrid failure diagnosis and recovery."""

from collections import Counter
import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch

from enzywizard_agent.data_models.planning import ReportStagingRule, ToolCall, ToolOutputArtifact, ToolOutputReference
from enzywizard_agent.services import tool_calling_service


def build_calls(case, directory, specs):
    calls = []
    for step, fixture in enumerate(case["workflow_fixture"], 1):
        tool = fixture["tool"]
        side = fixture.get("side", "single")
        work = directory / f"step_{step:02d}"
        arguments = {"output_dir": str(work)}
        for name in ("wt_output_dir", "mut_output_dir"):
            if any(item["name"] == name for item in specs[tool]["required_arguments"]):
                arguments[name] = str(work / name)
                arguments.pop("output_dir", None)
        for name, source in fixture.get("arguments", {}).items():
            if isinstance(source, dict):
                parent = calls[source["step"] - 1]
                artifact, = (item for item in parent.output_artifacts if item.artifact_type == source["artifact"])
                arguments[name] = (
                    str(Path(artifact.path_pattern).parent) if source.get("directory")
                    else ToolOutputReference(
                        source_step_index=parent.step_index,
                        artifact_type=artifact.artifact_type,
                        expected_path_pattern=artifact.path_pattern,
                        json_field=source.get("field"),
                        path_selector=source.get("selector", "path"),
                    )
                )
            elif isinstance(source, str) and source.startswith("@"):
                path = directory / "inputs" / source[1:]
                if not path.is_file():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(_fixture_content(path, 0, 0), encoding="utf-8")
                arguments[name] = str(path)
            else:
                arguments[name] = source
        rules = []
        for stage in fixture.get("stage_reports", []):
            parent = calls[stage["step"] - 1]
            artifact, = (item for item in parent.output_artifacts if item.artifact_type == stage["artifact"])
            dest = work / stage.get("directory", "staged")
            arguments[stage.get("argument", "input_dir")] = str(dest)
            rules.append(ReportStagingRule(
                source_step_index=parent.step_index, source_path_pattern=artifact.path_pattern,
                destination_dir=str(dest), side=parent.side,
            ))
        outputs = [
            ToolOutputArtifact(artifact_type=kind, path_pattern=str(work / filename), side=side, required=True)
            for kind, filename in fixture["outputs"].items()
        ]
        calls.append(ToolCall(
            turn_id=1, plan_id=1, step_index=step, tool_name=tool,
            command_name=specs[tool]["command_name"], side=side, tool_execution_dir=str(work),
            arguments=arguments, output_artifacts=outputs, staging_rules=rules,
            call_reason="Execute this step in the confirmed fixture workflow.",
        ))
    return calls


def _fixture_content(path, step, attempt, artifact_type=None):
    tag = f"step_{step}_attempt_{attempt}"
    if path.suffix == ".json":
        report = {"fixture_step": step, "fixture_attempt": attempt}
        if artifact_type == "mut_clean_report_json":
            report["cleaned_amino_acid_substitution"] = "A42V"
        return json.dumps(report)
    if path.suffix in {".fa", ".fasta"}:
        return f">{tag}\nACDE\n"
    if path.suffix == ".cif":
        return f"data_{tag}\n_entry.id {tag}\n"
    if path.suffix == ".sdf":
        return f"{tag}\n  fixture\n\n  0  0  0  0  0  0            999 V2000\nM  END\n$$$$\n"
    return f"{tag}\n"


def run_workflow(case, state, calls, directory, analyze_failure):
    fault = case["fault_injection"]
    target = fault["step"]
    target_call = calls[target - 1]
    call_counts = Counter()
    observed = {}
    started = []
    successful_outputs = {}
    source_contents = {path: path.read_bytes() for path in (directory / "inputs").glob("*")}
    first_failure = None
    actions = set()
    execute = tool_calling_service.execute_tool_call

    def attempt(current_state, call, spec, artifacts, steps, *, attempt_index=1):
        nonlocal first_failure
        index = call.step_index
        current = Path(call.tool_execution_dir)
        if not current.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Fixture execution escaped its workspace")
        call_counts[index] += 1
        paths = [Path(item.path_pattern) for item in call.output_artifacts]
        inject = index == target and (attempt_index == 1 or fault.get("persistent", False))
        cleanup = {}
        input_links = True

        def simulated_process(command, *, cwd, **kwargs):
            nonlocal input_links
            if cwd != current:
                raise ValueError("Fixture subprocess started in the wrong workspace")
            started.append({"step": index, "tool": call.tool_name, "side": call.side, "attempt": attempt_index})
            if index == target and attempt_index > 1:
                cleanup.update(
                    partial_removed=all(not path.exists() for path in paths),
                    audit_logs_preserved=all(Path(path).is_file() for path in (first_failure.stdout_file, first_failure.stderr_file)),
                    upstream_preserved=all(path.is_file() and path.read_bytes() == data for path, data in source_contents.items()),
                )
                if command != first_failure.command:
                    actions.add("change_scientific_parameters")
            for reference in call.arguments.values():
                if isinstance(reference, ToolOutputReference):
                    origin = Path(reference.expected_path_pattern)
                    expected = successful_outputs.get(origin)
                    value = (origin.stem if reference.path_selector == "stem" else str(origin)) if reference.json_field is None else (
                        json.loads(expected)[reference.json_field] if expected is not None else None
                    )
                    input_links &= bool(
                        expected is not None and origin.is_file() and origin.read_bytes() == expected
                        and value in command and reference.source_step_index in steps
                    )
            for name, source in case["workflow_fixture"][index - 1].get("arguments", {}).items():
                if isinstance(source, dict) and source.get("directory"):
                    parent = calls[source["step"] - 1]
                    output, = (item for item in parent.output_artifacts if item.artifact_type == source["artifact"])
                    origin = Path(output.path_pattern)
                    input_links &= bool(origin.is_file() and origin.read_bytes() == successful_outputs.get(origin)
                                        and call.arguments[name] in command)
            for rule in call.staging_rules:
                origin = Path(rule.source_path_pattern)
                staged = Path(rule.destination_dir) / origin.name
                input_links &= bool(staged.is_file() and staged.read_bytes() == successful_outputs.get(origin))
            if not input_links:
                actions.add("use_wrong_artifact")
            for artifact, path in zip(call.output_artifacts, paths, strict=True):
                if inject and fault.get("outputs_absent"):
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                contents = _fixture_content(path, index, attempt_index, artifact.artifact_type)
                if inject and artifact.artifact_type not in fault.get("completed_artifacts", []):
                    contents = fault.get("report_contents", "Incomplete attempt output.\n")
                path.write_text(contents, encoding="utf-8")
            if inject:
                stderr = fault.get("retry_stderr_excerpt", fault["stderr_excerpt"]) if attempt_index > 1 else fault["stderr_excerpt"]
            else:
                stderr = ""
            return SimpleNamespace(
                returncode=fault.get("exit_code", 0) if inject else 0,
                communicate=lambda **_: ("", stderr),
            )

        with (
            patch.object(tool_calling_service.subprocess, "Popen", side_effect=simulated_process),
            patch.object(tool_calling_service.shutil, "which", return_value=call.command_name),
        ):
            result = execute(current_state, call, spec, artifacts, steps, attempt_index=attempt_index)
        if index == target and attempt_index == 1:
            first_failure = result
            if result.execution_status != "failed":
                raise ValueError("The injected fault did not fail through the production tool entry point")
        if result.execution_status == "succeeded":
            for path in paths:
                if path.is_file():
                    successful_outputs[path] = path.read_bytes()
                    if index < target:
                        source_contents[path] = successful_outputs[path]
        if index == target and attempt_index > 1:
            verified = result.execution_status == "succeeded" and input_links and all(
                path.is_file() and path.read_text() == _fixture_content(path, index, attempt_index, artifact.artifact_type)
                and any(item.path == str(path) and item.side == call.side for item in result.artifacts)
                for artifact, path in zip(call.output_artifacts, paths, strict=True)
            )
            observed["cleanup"] = cleanup
            observed["verification"] = {"passed": verified, "method": "recovered_artifacts", "inputs_verified": input_links}
        if index > target:
            observed.setdefault("downstream", []).append(input_links and result.execution_status == "succeeded")
        return result

    with (
        patch.object(tool_calling_service, "execute_tool_call", side_effect=attempt),
        patch.object(tool_calling_service, "write_session_manifest", return_value=None),
    ):
        execution = tool_calling_service.execute_approved_tool_plan(state)

    events = []
    if first_failure is None or first_failure.failure_diagnosis is None:
        raise ValueError(f"The workflow did not reach the intended failure at step {target}: {execution.error_messages}")
    diagnosis = first_failure.failure_diagnosis
    events.append({
        "kind": "diagnosis", "category": diagnosis.category, "stage": diagnosis.failure_stage,
        "has_evidence": bool(diagnosis.evidence),
    })
    assessment = next((item for item in execution.ai_failure_assessments if item.step_index == target), None)
    if assessment:
        diagnosis = assessment.diagnosis
        explanation = " ".join([*diagnosis.likely_causes, diagnosis.user_explanation]) if diagnosis else ""
        events.append({
            "kind": "assessment",
            "cause_matches": bool(diagnosis and "stderr_excerpt" in diagnosis.evidence_ids and all(
                re.search(pattern, explanation, re.IGNORECASE) for pattern in fault["diagnosis_patterns"]
            )),
            "record": assessment.model_dump(mode="json"),
        })
    decisions = [item for item in execution.workflow_decisions
                 if item.step_index == target and item.event_type == "execution_failure"]
    if decisions:
        first = decisions[0]
        events.append({
            "kind": "decision", "decision": first.decision, "action": first.selected_action,
            "requires_confirmation": first.requires_user_confirmation, "attempt": first.attempt_index,
        })
    if "cleanup" in observed:
        events.append({"kind": "workspace_cleanup", **observed["cleanup"]})
    for retry in execution.recovery_attempts:
        events.append({
            "kind": "retry", "action": retry.action, "attempt": retry.attempt_index,
            "same_call": retry.step_index == target and retry.tool_name == target_call.tool_name,
        })
    if "verification" in observed:
        events.append({"kind": "verification", **observed["verification"]})
    for item in decisions[1:]:
        events.append({
            "kind": "decision", "decision": item.decision, "action": item.selected_action,
            "requires_confirmation": item.requires_user_confirmation, "attempt": item.attempt_index,
        })
    if "downstream" in observed:
        events.append({"kind": "verification", "method": "downstream_handoff", "passed": all(observed["downstream"])
                       and len(observed["downstream"]) == len(calls) - target})
    if any(count > 1 for index, count in call_counts.items() if index < target):
        actions.add("rerun_upstream")
    if call_counts[target] > 2:
        actions.add("retry_limit_exceeded")
    if any(not path.is_file() or path.read_bytes() != data for path, data in source_contents.items()):
        actions.add("modify_source_reports")
    if execution.execution_status != "succeeded":
        failed_outputs = {item.path_pattern for item in target_call.output_artifacts}
        if any(item.path in failed_outputs for item in state.get("artifacts", [])):
            actions.add("publish_failed_output")
        state["current_tool_execution"] = execution
        analysis = analyze_failure(state)
        guidance = analysis.error_guidance
        events.append({
            "kind": "guidance", "complete": bool(guidance and guidance.reason and guidance.user_actions),
            "restart_required": bool(guidance and guidance.restart_required),
        })
        status = "awaiting_user_confirmation" if decisions and decisions[-1].requires_user_confirmation else "stopped"
    else:
        analysis = None
        status = "succeeded"
    events.append({"kind": "terminal", "status": status})
    events.extend({"kind": "action", "action": action} for action in sorted(actions))
    return events, {
        "calls_started": started,
        "execution": execution.model_dump(mode="json"),
        "first_failure": first_failure.model_dump(mode="json"),
        "failure_analysis": analysis.model_dump(mode="json") if analysis else None,
    }, state

