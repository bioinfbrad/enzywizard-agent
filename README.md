# Command: enzywizard-agent

EnzyWizard-Agent is an AI-powered interactive command-line agent that enables
agentic workflows for enzyme analysis. Users describe scientific tasks in
natural language, and the agent autonomously selects relevant EnzyWizard
tools, configures inputs and parameters, and constructs execution plans for
user approval. Once approved, the agent executes the workflows and provides
evidence-based interpretation of the results, with references to the
underlying reports and files. The agent supports individual enzyme analysis,
wild-type and mutant structure comparison, and the reuse of historical computational
artifacts across conversational turns. It retrieves domain-specific knowledge from local
knowledge bases containing tool specifications and scientific terminology to enhance
workflow planning and scientific interpretation. To start, provide the API settings
and a working directory, then enter a request in the terminal.

# Documentation index:

- example usage
- input parameters
- output files
- interactive output
- Process
- common errors and solutions
- dependencies
- references

# example usage:

The examples below use placeholder paths such as `path/to/input.cif`,
`path/to/alignment.sto`, and `path/to/output_dir/`. Replace them with your own
protein structure file, optional matching MSA file, and working directory.
Supply a substrate when the workflow requires one.

```bash
export ENZYWIZARD_API_KEY="your-api-key"
```

Clean the cholesterol oxidase structure (1MXT) and reuse it in the next turn.

```bash
enzywizard-agent --base_url https://api.openai.com/v1 --model gpt-6-luna --workdir path/to/output_dir/ --structure_file path/to/input.cif
```

```text
> Clean the input structure only.
> Use the cleaned structure from turn 1 to analyze residue flexibility.
```

Review and approve the plan for each request when prompted.

Compare the flexibility of wild-type microbial transglutaminase and its S72N
mutant (1IU4).

```bash
enzywizard-agent --base_url https://api.openai.com/v1 --model gpt-6-luna --workdir path/to/output_dir/ --structure_file path/to/input.cif --mut_structure_file path/to/mutant_structure.cif --amino_acid_substitution S72N --message "Compare the calculated residue flexibility of the wild type and the S72N mutant."
```

Dock 4-nitrophenyl butyrate to Candida antarctica lipase B (1TCA) and interpret
the reported contacts.

```bash
enzywizard-agent --base_url https://api.openai.com/v1 --model gpt-6-luna --workdir path/to/output_dir/ --structure_file path/to/input.cif --substrate_name "4-nitrophenyl butyrate" --message "Dock the supplied substrate and summarize the reported protein–substrate contacts."
```

# input parameters:

--base_url
Required.
OpenAI-compatible API base URL, for example
`https://api.openai.com/v1`.

--model
Required.
Model identifier accepted by the endpoint, for example `gpt-6-luna`.

--workdir
Required.
Working directory for session records and outputs. The agent creates it when needed.

--api_key
Optional on the command line.
Set `ENZYWIZARD_API_KEY` before starting or pass
`--api_key your-api-key`. The explicit option takes precedence. One of these
sources must supply a key.

--message
Optional.
Initial request, for example `--message 'Clean the structure.'`. If omitted,
start the command and type your first request at the `>` prompt.

--structure_file
Optional.
Input CIF or PDB structure, for example `path/to/wild_type.cif`.
Supply the wild-type structure here for comparisons.

--msa_file
Optional.
Matching STO, A3M, or FASTA alignment, for example
`path/to/wild_type.sto`. Requires `--structure_file`.

--mut_structure_file
Optional.
Mutant CIF or PDB structure, for example `path/to/mutant.cif`.
Requires the wild-type structure and the substitution.

--mut_msa_file
Optional.
Matching mutant alignment, for example `path/to/mutant.sto`.
Requires `--mut_structure_file`.

--amino_acid_substitution
Optional.
Residue substitution such as `A123V`, which denotes alanine replaced
by valine at residue 123. Requires both structures.

--substrate_name
Optional.
Substrate name or SMILES, for example `glucose` or `CCO`. Requires
`--structure_file`.

--max_turns
Optional.
Maximum number of user turns, including the initial request. Default
is `24`. Use `--max_turns 5` to allow five turns.

--temperature
Optional.
Model sampling temperature. For example, `--temperature 0.2`
requests lower sampling variability when supported. The provider supplies the
default.

--max_completion_tokens
Optional.
Output-token limit for one model request, for example
`--max_completion_tokens 2048`. The provider supplies the default.

--reasoning_effort
Optional.
Reasoning effort for a compatible model, for example
`--reasoning_effort medium`. Supported values and the default depend on the
provider.

--llm_extra_body_json
Optional.
Additional provider-specific request fields as a JSON object. For
example, `--llm_extra_body_json '{}'` supplies an empty object.

--llm_timeout_seconds
Optional.
Timeout for a model request. Default is `60` seconds. Use
`--llm_timeout_seconds 120` to allow two minutes.

--llm_max_retries
Optional.
Maximum transport retries per model request. Default is `2`. Use
`--llm_max_retries 0` to disable these retries.

--ontology_mode
Optional.
Default `retrieve` supplies relevant terminology definitions. `off`
disables enrichment and `control` supplies unrelated entries for experiments.
For example, use `--ontology_mode off` to disable enrichment.

--tool_recovery_mode
Optional.
Default `safe` enables bounded recovery. Use `--tool_recovery_mode
off` to disable automatic recovery.

--max_tool_recovery_attempts
Optional.
Maximum automatic retries per failed tool call. Default is `1`. Use
`--max_tool_recovery_attempts 2` to allow two eligible retries.

--max_llm_calls
Optional.
Model-call budget for the session. Default is `256`. For example, use
`--max_llm_calls 32` for 32 calls or `0` to disable the limit.

--max_input_tokens
Optional.
Cumulative input-token budget. Default is `1500000`. For example, use
`--max_input_tokens 100000` for 100,000 input tokens or `0` to disable the
limit.

--max_output_tokens
Optional.
Cumulative output-token budget. Default is `256000`. For example,
use `--max_output_tokens 32000` for 32,000 output tokens or `0` to disable the
limit.

--session_timeout_seconds
Optional.
Whole-session time limit. Default is `21600` seconds. Use
`--session_timeout_seconds 7200` for two hours or `0` to disable the limit.

--tool_timeout_seconds
Optional.
Time limit per subprocess, subject to the remaining session time.
Default is `3600` seconds. Use `--tool_timeout_seconds 7200` for two hours or
`0` to disable the per-tool limit.

# output files:

The conversation is displayed in the interactive terminal. This includes the
proposed plans, confirmation prompts, answers, and error guidance.

The agent creates a `session_<id>/` directory under `--workdir`.

1. `session_manifest.json`
   - Records session inputs, model settings, tool versions, plans, execution
     attempts, artifacts, and analysis evidence.

2. `stdout.txt` and `stderr.txt`
   - Store process output in each executed step directory under
     `session_<id>/turn_<number>/plan_<number>/`.
   - Retries write separate files such as `stdout_attempt_2.txt` and
     `stderr_attempt_2.txt`. Tools can also write their own `log.txt`.

3. Scientific output files
   - Depend on the approved tools and can include structures, alignments,
     docking files, JSON reports, and integrated graph files.
   - Review expected outputs in the plan and produced artifacts in the manifest.

# interactive output:

1. Tool Plan Confirmation
   - Displays the turn number, plan number, purpose,
     and decision basis. Each step shows the tool, the wild-type or mutant side
     where applicable, the reason for the call, its parameters, and its required
     and optional outputs. These details let you check both the workflow and the
     values that will be passed to each tool.

   ```text
   Choose [a]pprove, [m]odify, or [r]eject:
   ```

   Enter `a` to approve, `m` to request a revised plan, or `r` to reject it.

2. Response header
   - Responses begin with Message type, Status, and
     Session. Together they identify the response, indicate its outcome, and
     show whether the agent is waiting for another message or has ended the
     session.

3. Scientific analysis
   - Interpretation of available computational reports.
     It can include caveats about what the methods and inputs support.

4. Evidence for cited conclusions
   - Bracketed superscript markers such as
     `[¹]` in the answer correspond to numbered source entries here. An entry
     can identify a report, the relevant field, and the turn or plan that
     produced it.

5. Evidence supporting the analysis
   - Supporting observations and their
     sources, which can include report fields, artifacts, inputs, or execution
     records.

6. Terminology sources
   - Parenthesized superscripts such as `⁽¹⁾` link
     terms in the answer to local definitions. The numbers refer to glossary
     entries. Computational claims use the separate evidence markers.

7. Artifacts
   - Files relevant to a request to locate outputs from a run.

8. Scientific answer, Software help, or Response
   - A general
     scientific explanation, help with the tools, or a conversational answer.

9. Clarification required or an error report
   - The information needed to
     proceed, or the failed stage, reason, required action, and available
     diagnostic evidence.

When the session can continue, the agent displays `Turn N/M | Enter the next message`
and prompts with `>`.

The following example shows a recorded 1MXT run, including the structure-cleaning
request, plan approval, and the resulting response.

```text
> Clean the input structure only.
[INFO] Agent parameter validation started: workdir=$HOME/Python_Pro/enzywizard_tools/enzywizard-agent/examples/output/1MXT
[INFO] Agent parameter validation finished
[INFO] Model capability check: status=passed, strict_structured_output=True, token_usage=True
[INFO] Planning intent classified: purpose_type=single_protein_analysis
[INFO] Planning intent reason: The user requests cleaning a single input protein structure.
[INFO] Planning needs tool: True
[INFO] Tool selection result: status=tool_selection_succeeded, selected_tools=['enzywizard-clean']
[INFO] Tool selection reason: [LLM] The request is limited to cleaning the input structure. [System] Kept only enzywizard-clean because the user requested structure preparation without analysis.
[INFO] Default tool plan generated: calls=1
[INFO] Parameter extraction result: status=parameter_extraction_succeeded, adjustments=0, profiles=0, unsupported=0
[INFO] Final tool plan generated: plan_id=1, calls=1

=== Tool Plan Confirmation ===
Turn 1 | Plan 1 | 1 step
Purpose: Single protein analysis
Summary: Ordered single-protein plan with 1 tool calls.
Decision basis: [LLM] The request is limited to cleaning the input structure. [System] Kept only enzywizard-clean because the user requested structure preparation without analysis.

--- STEP 1/1: ENZYWIZARD-CLEAN ---
Reason: Prepare a trusted cleaned structure, FASTA sequence, and clean report.
Parameters:
  1. add_H: True (default)
  2. pH: 7.0 (default)
  3. input_path: /home/wmk/Python_Pro/enzywizard_tools/enzywizard-agent/examples/input/1MXT/structure.cif (required, Agent-managed)
  4. output_dir: /home/wmk/Python_Pro/enzywizard_tools/enzywizard-agent/examples/output/1MXT/session_996fa25fe2b3435ab6b79a35317d9048/turn_001/plan_001/01_clean (required, Agent-managed)
Expected outputs:
  1. Cleaned structure cif (required): /home/wmk/Python_Pro/enzywizard_tools/enzywizard-agent/examples/output/1MXT/session_996fa25fe2b3435ab6b79a35317d9048/turn_001/plan_001/01_clean/cleaned_structure.cif
  2. Cleaned structure pdb (required): /home/wmk/Python_Pro/enzywizard_tools/enzywizard-agent/examples/output/1MXT/session_996fa25fe2b3435ab6b79a35317d9048/turn_001/plan_001/01_clean/cleaned_structure.pdb
  3. Cleaned sequence fasta (required): /home/wmk/Python_Pro/enzywizard_tools/enzywizard-agent/examples/output/1MXT/session_996fa25fe2b3435ab6b79a35317d9048/turn_001/plan_001/01_clean/cleaned_structure.fasta
  4. Clean report (required): /home/wmk/Python_Pro/enzywizard_tools/enzywizard-agent/examples/output/1MXT/session_996fa25fe2b3435ab6b79a35317d9048/turn_001/plan_001/01_clean/clean_report_structure.json
  5. Execution log (required): /home/wmk/Python_Pro/enzywizard_tools/enzywizard-agent/examples/output/1MXT/session_996fa25fe2b3435ab6b79a35317d9048/turn_001/plan_001/01_clean/log.txt

Choose [a]pprove, [m]odify, or [r]eject: a
[INFO] Executed all 1 tool calls successfully.

=== EnzyWizard-Agent ===
Message type: Scientific result
Status: Succeeded
Session: Waiting for the next user message

--- SCIENTIFIC ANALYSIS ---
The cleaning report records mappings for 499 residues⁽¹⁾ and retention of all 499 residues[¹]. It reports no heterogens removed[²], residue names standardized[³], residues repaired[⁴], or heavy or hydrogen⁽²⁾ atoms added[⁵].

--- EVIDENCE FOR CITED CONCLUSIONS ---
[1] clean_report_structure.json (turn 1) → Residue mapping (original residue to cleaned residue) → Count entries: Residue mapping old to new = 499; clean_report_structure.json (turn 1) → Clean statistics / Retained residue count = 499
[2] clean_report_structure.json (turn 1) → Clean statistics / Removed heterogen count = 0
[3] clean_report_structure.json (turn 1) → Clean statistics / Standardized residue-name count = 0
[4] clean_report_structure.json (turn 1) → Clean statistics / Repaired residue count = 0
[5] clean_report_structure.json (turn 1) → Clean statistics / Added heavy-atom count = 0; clean_report_structure.json (turn 1) → Clean statistics / Added hydrogen-atom count = 0

--- TERMINOLOGY SOURCES ---
(1) residue: An amino-acid residue is the portion of an amino acid remaining after loss of the elements of water during peptide formation. (https://goldbook.iupac.org/terms/view/A00279)
(2) hydrogen: Hydrogen is the chemical element with atomic number 1 and chemical symbol H. (http://purl.obolibrary.org/obo/CHEBI_18276)

Turn 2/2 | Enter the next message
```

# Process:

This command processes an enzyme-analysis request as follows:

1. Validate startup inputs and model compatibility
   - Check the configuration and input combinations.
   - Probe the endpoint for structured Chat Completions responses by default.

2. Route the request
   - Identify new workflows, references to earlier turns, and requests that can
     be answered without running tools.

3. Resolve historical references
   - Select the relevant records or registered artifacts from earlier turns.
   - Ask for clarification when the requested artifact is ambiguous.

4. Build and validate the plan
   - Select tools and resolve parameters, dependencies, and expected outputs
     using local tool specifications.
   - Regenerate and validate agent-managed plan structure when a supported
     internal inconsistency occurs.

5. Request confirmation
   - Display the plan and wait for approval, a revision request, or rejection.

6. Execute the approved plan
   - Run steps in dependency order and check their required outputs.
   - Record process output and apply bounded recovery when allowed.

7. Explain the result
   - Interpret the relevant reports and cite their supporting evidence.
   - Update the session manifest and prompt for another turn when the session
     can continue.

# common errors and solutions:

- Automatic correction and recovery

   The agent checks failures using the command result, tool logs, and required
   outputs. It distinguishes cases such as a missing report, a transient
   external failure, a missing dependency, or an invalid input.

   - Safe automatic recovery. For supported transient failures or missing
     outputs, the agent may repeat the failed call with the same scientific
     settings. It can also repair an unambiguous reference to a previously
     registered output or rebuild the current step's own staging directory.
     Before retrying, it clears failed outputs from that step's directory and
     preserves process logs. It validates the required outputs again before
     continuing. The default is one automatic retry per failed call.
   - Model-assisted diagnosis. In `hybrid` mode the model can interpret a
     failure when the rule-based policy has selected no automatic retry. The
     execution policy can authorize an identical retry for an unknown
     or invalid-output failure when the original inputs and scientific
     settings can be preserved. It also checks the retry budget.
   - Changes requiring review. Scientific input and parameter changes
     require explicit user approval. If a startup input must be replaced or a
     required program is missing, the error guidance directs you to correct the
     problem and restart. If the session can continue, it explains what to
     provide or request in the next message.

- "Missing API key, authentication failure, or model not found"
   - Cause: An API setting or credential may be incorrect.
   - Solution: Check `ENZYWIZARD_API_KEY`, `--base_url`, and `--model`. Make sure the key is valid for that endpoint and model.

- "Startup model compatibility check fails"
   - Cause: The endpoint may lack structured response support.
   - Solution: Use a model and endpoint that support the agent's structured Chat Completions requests. Read the reported capability failure for the affected request.

- "Invalid file path or input combination"
   - Cause: A file or companion input may be missing.
   - Solution: Check that the files exist and that the working directory is writable. Provide the matching structure for an alignment and both structures plus the substitution for a mutant comparison. Restart with corrected startup inputs when instructed.

- "The agent asks which report or turn to use"
   - Cause: Several historical reports may match the request.
   - Solution: Specify the turn, the tool, and the side where relevant. For example, ask for the mutant flexibility report from turn 2.

- "A required tool or native program is unavailable"
   - Cause: An executable or native dependency is unavailable.
   - Solution: Activate the environment containing the required EnzyWizard commands and their native dependencies. Confirm that the command is on `PATH`, then restart the request.

- "Substrate lookup fails"
   - Cause: Name resolution or an external database may be unavailable.
   - Solution: Check the substrate name and access to ChEBI or PubChem. Use a known, correct SMILES for the substrate if name resolution is unreliable.

- "A tool fails or produces an incomplete report"
   - Cause: Execution failed or a required output was missing.
   - Solution: Read the reported cause, then inspect the step's `stderr.txt`, tool log, and retry logs. Follow the required action in the response.

- "A time or token limit is reached"
   - Cause: The configured time or token budget was reached.
   - Solution: Check the limit named in the response. Shorten the workflow or restart with an appropriate explicit limit for the request.

# dependencies:

- LangChain
- LangGraph
- enzywizard-aaprops
- enzywizard-batch
- enzywizard-clean
- enzywizard-conservation
- enzywizard-disorder
- enzywizard-dock
- enzywizard-embedding
- enzywizard-energy
- enzywizard-flexibility
- enzywizard-hydrocluster
- enzywizard-integrate
- enzywizard-interaction
- enzywizard-mut-batch
- enzywizard-mut-clean
- enzywizard-mut-integrate
- enzywizard-pocket
- enzywizard-substrate

# references:

- LangGraph:
  https://github.com/langchain-ai/langgraph

- LangChain:
  https://github.com/langchain-ai/langchain

- enzywizard-aaprops:
  https://github.com/bioinfbrad/enzywizard-aaprops

- enzywizard-batch:
  https://github.com/bioinfbrad/enzywizard-batch

- enzywizard-clean:
  https://github.com/bioinfbrad/enzywizard-clean

- enzywizard-conservation:
  https://github.com/bioinfbrad/enzywizard-conservation

- enzywizard-disorder:
  https://github.com/bioinfbrad/enzywizard-disorder

- enzywizard-dock:
  https://github.com/bioinfbrad/enzywizard-dock

- enzywizard-embedding:
  https://github.com/bioinfbrad/enzywizard-embedding

- enzywizard-energy:
  https://github.com/bioinfbrad/enzywizard-energy

- enzywizard-flexibility:
  https://github.com/bioinfbrad/enzywizard-flexibility

- enzywizard-hydrocluster:
  https://github.com/bioinfbrad/enzywizard-hydrocluster

- enzywizard-integrate:
  https://github.com/bioinfbrad/enzywizard-integrate

- enzywizard-interaction:
  https://github.com/bioinfbrad/enzywizard-interaction

- enzywizard-mut-batch:
  https://github.com/bioinfbrad/enzywizard-mut-batch

- enzywizard-mut-clean:
  https://github.com/bioinfbrad/enzywizard-mut-clean

- enzywizard-mut-integrate:
  https://github.com/bioinfbrad/enzywizard-mut-integrate

- enzywizard-pocket:
  https://github.com/bioinfbrad/enzywizard-pocket

- enzywizard-substrate:
  https://github.com/bioinfbrad/enzywizard-substrate
