# IU X-ray Exchange Contract

Version: 1

## Shared storage

Shared Google Drive folder: IU_Xray_project

Colab path when available through My Drive:
 /content/drive/MyDrive/IU_Xray_project

Code and documentation are stored in GitHub.
Dataset files and generated outputs are stored in shared Drive.

## Dataset identity

Both contributors must use the same dataset source and revision.

Record the dataset source and revision before extraction starts.

study_id is the original study/report identifier, converted to a string.
When the selected dataset uses uid, study_id = str(uid).

Do not replace study identifiers with row numbers.
Do not add or remove leading zeroes.

## Text reports

Owner: Ikhlasse

Output directory: reports/
Filename: {study_id}.txt
Encoding: UTF-8
Language: English
Unit: one file per study/report

Sections:
- INDICATION
- FINDINGS
- IMPRESSION

Preserve the original clinical wording, including negation.
Use an empty section when the source section is missing.
Do not invent missing content.

## Image descriptions

Owner: Khadija

Output directory: vlm/
Filename: {study_id}.json
Encoding: UTF-8
Language: English
Unit: one JSON file per study/report

Required fields:
- study_id: string
- images: list of source image identifiers or filenames
- vlm_model: string identifying the model and version
- prompt_version: string
- description: string
- created_at: UTC timestamp in ISO 8601 format

Use the images actually associated with the study.
Do not assume that every study has two images.
Keep generated descriptions separate from reference reports.

## Joining outputs

Join reports and image descriptions using study_id.

The filename stem must match study_id.

If image processing fails, record the error separately.
Do not create a successful description containing an error message.

## Ownership and changes

Ikhlasse writes reports/.
Khadija writes vlm/.

Do not overwrite the other contributor's outputs.

Agree on schema changes before applying them.
Update the contract version when the schema changes.

## Import provenance

Preserve study_id and source provenance during local import.

Reference report content and VLM-generated content must remain distinguishable.