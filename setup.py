from pathlib import Path
from runpy import run_path

from setuptools import find_namespace_packages, setup

ROOT = Path(__file__).resolve().parent
VERSION = run_path(str(ROOT / "src/enzywizard_agent/version.py"))["__version__"]

setup(
    name="enzywizard-agent",
    version=VERSION,
    author="bioinfbrad",
    description="An interactive agent for planning, running and interpreting enzyme analyses.",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/bioinfbrad/enzywizard-agent",
    license="MIT",
    python_requires=">=3.10",
    package_dir={"": "src"},
    packages=find_namespace_packages(where="src", include=["enzywizard_agent", "enzywizard_agent.*"]),
    package_data={
        "enzywizard_agent.knowledge_base": ["*.yaml"],
        "enzywizard_agent.knowledge_base.enzywizard_tool_specs": ["*.yaml"],
    },
    install_requires=[
        "langchain-core>=1.6.0,<2",
        "langchain-openai>=1.6.0,<2",
        "langgraph>=1.2.11,<2",
        "langgraph-checkpoint>=4.2.0,<5",
        "pydantic>=2.13.4,<3",
        "PyYAML>=6.0.3,<7",
    ],
    entry_points={"console_scripts": ["enzywizard-agent = enzywizard_agent.cli:main"]},
    classifiers=[
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
    ],
)
