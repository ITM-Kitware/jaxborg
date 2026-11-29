# Run and rebuild

Use the teacher collection from the [Expert distillation study](../expert-blue-distillation/README.md). Set `JAXBORG_TEACHER_COLLECTION` and `JAXBORG_TEACHER_REVISION` from the recorded collection, and set `JAXBORG_NATIVE_RUNTIME` for the CPU preparation step.

Set `JAXBORG_CLEF_MODEL`, `JAXBORG_CLEF_REVISION`, `JAXBORG_CLEF_MANIFEST`, and `JAXBORG_CLEF_MANIFEST_SHA256` to a released model bundle and its file manifest. The inference environment must provide the bundle's Python dependencies. Use the tracked launcher for CPU `prepare` followed by a one-GPU `infer` allocation.

    python study.py rebuild --cases "$EVIDENCE/prepare/panel/cases.json" --responses "$EVIDENCE/infer/flash/responses.json"
