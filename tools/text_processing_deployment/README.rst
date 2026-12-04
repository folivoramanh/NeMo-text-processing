**Text Processing Deployment**
=========================================

Introduction
------------

The experimental, opt-in `multilingual deferred-cardinal runtime
<MULTILINGUAL_RUNTIME.md>`_ supports native and lookahead profiles, paired
offline exports, persistent workers, and exact result caching. Its Python
runtime bundle is separate from the Sparrowhawk FAR export below. See the
`multilingual pytest validation <MULTILINGUAL_PYTEST_VALIDATION.md>`_ for scope
and known baseline failures.

This folder provides scripts to deploy WFST-based grammars in `NeMo Text Processing <https://github.com/NVIDIA/NeMo/tree/stable/nemo_text_processing>`_ for
for production.

See `documentation <https://docs.nvidia.com/deeplearning/nemo/user-guide/docs/en/main/>`_ for details.
