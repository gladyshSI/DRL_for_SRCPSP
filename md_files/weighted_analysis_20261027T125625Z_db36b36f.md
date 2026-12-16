# Weighted SRL analysis

Objective: planned makespan + alpha × expected mean start delay.

Separate cohorts have different instances or scenario banks and must not be compared.

## Cohort c13014c0b4bf

| Policy | Alpha | Mean C | Mean D | Mean J | Seeds |
|---|---:|---:|---:|---:|---:|
| r0 coaml_zero_shot / pretrained / threshold 0.5 | 1 | 82.500 | 3.20518 | 85.705 | 1 |
| r0 coaml_zero_shot / zero / threshold None | 1 | 78.750 | 3.73990 | 82.490 | 1 |
| r0 scratch_srl / pretrained / threshold 0.5 | 1 | 172.000 | 5.97671 | 177.977 | 1 |
| r0 coaml_srl / pretrained / threshold 0.5 (unadapted selection) | 1 | 82.500 | 3.21064 | 85.711 | 1 |
| r0 scratch_srl / zero / threshold None | 1 | 173.500 | 6.14488 | 179.645 | 1 |
| r0 coaml_srl / zero / threshold None (unadapted selection) | 1 | 79.000 | 3.73748 | 82.737 | 1 |

Report 0: coaml_srl:pretrained:0 and coaml_zero_shot:pretrained:0 have identical tensors but different evaluations; investigate repeatability.
Report 0: coaml_srl:zero:0 and coaml_zero_shot:zero:0 have identical tensors but different evaluations; investigate repeatability.

Legacy-trained policies are rescored retrospectively; their weights were not trained for this objective.
Intervals describe topology variation conditional on the trained seeds. A single seed has no estimated seed deviation.

