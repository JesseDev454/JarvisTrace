# Gate C measured results

Local development data only. See GATE_C_REPORT.md for protocols and limits. Timing is in milliseconds unless marked. Memory is peak allocated PyTorch MiB.

## Controlled crops and SugarCrepe

| Encoder | First /14 | Top five /14 | Spatial /4 | Pairs /28 | Images/s | Median text | MiB |
|---|---|---|---|---|---|---|---|
| openclip | 9 | 13 | 1 | 20 | 59.34 | 19.66 | 599.04 |
| 384 | 11 | 14 | 3 | 22 | 42.59 | 20.77 | 750.27 |
| 512 | 11 | 14 | 3 | 22 | 38.29 | 19.26 | 759.71 |
| qwen | 9 | 14 | 1 | 24 | 4.99 | 132.52 | 4100.36 |
| fg | 8 | 14 | 1 | 24 | 63.16 | 4.72 | 1505.06 |

## Target ranks by object

| Target | openclip | 384 | 512 | qwen | fg |
|---|---|---|---|---|---|
| laptop_red_sticker | 1 | 1 | 1 | 1 | 1 |
| laptop_nasa_sticker | 1 | 1 | 1 | 1 | 5 |
| plain_silver_laptop | 1 | 1 | 2 | 1 | 2 |
| bottle_yellow_cap | 8 | 2 | 2 | 2 | 2 |
| notebook_sen403 | 1 | 2 | 1 | 1 | 1 |
| green_notebook_bio101 | 1 | 1 | 1 | 1 | 1 |
| backpack_stripes_redzip | 1 | 1 | 1 | 1 | 1 |
| plain_black_backpack | 2 | 1 | 1 | 1 | 1 |
| textbook_algorithms | 1 | 1 | 1 | 2 | 1 |
| textbook_os | 1 | 1 | 1 | 1 | 2 |
| earbud_case_white | 3 | 1 | 1 | 3 | 3 |
| power_bank_black | 4 | 1 | 1 | 1 | 1 |
| wallet_brown | 1 | 1 | 1 | 2 | 1 |
| charger_white | 3 | 4 | 4 | 2 | 2 |

## Forced choices using text alone, each SugarCrepe column out of four

| Encoder | R6 pairs /7 | add_att | add_obj | replace_att | replace_obj | replace_rel | swap_att | swap_obj |
|---|---|---|---|---|---|---|---|---|
| openclip | 7 | 4 | 4 | 3 | 2 | 3 | 2 | 2 |
| 384 | 7 | 3 | 4 | 4 | 4 | 3 | 2 | 2 |
| 512 | 7 | 3 | 4 | 4 | 4 | 3 | 2 | 2 |
| qwen | 6 | 4 | 4 | 3 | 4 | 3 | 3 | 3 |
| fg | 5 | 4 | 4 | 4 | 4 | 3 | 2 | 3 |

## 25 controlled prompts, object localization only

| Encoder | First /17 | Top five /17 | MRR | Bottle rank | Bag rank | Raw returns /6 |
|---|---|---|---|---|---|---|
| openclip | 13 | 16 | 0.82 | 21 | 1 | 6 |
| 384 | 14 | 17 | 0.9 | 3 | 1 | 6 |
| 512 | 15 | 17 | 0.93 | 3 | 1 | 6 |
| qwen | 12 | 16 | 0.81 | 3 | 2 | 6 |
| fg | 12 | 17 | 0.83 | 2 | 1 | 6 |

## G507 ranking only, first / top five counts out of two

| Encoder | Frame | Crop | Fusion | Load s | Items/s | Warm | MiB |
|---|---|---|---|---|---|---|---|
| openclip | 1/1 | 2/2 | 1/1 | 6.98 | 61.82 | 5.57 | 599.04 |
| 384 | 0/1 | 1/2 | 2/2 | 6.99 | 45.32 | 6.91 | 750.27 |
| 512 | 0/1 | 1/2 | 2/2 | 6.89 | 40.87 | 6.51 | 759.71 |
| qwen | 1/1 | 1/2 | 1/1 | 9.19 | 10.95 | 54.47 | 4104.44 |
| fg | 2/2 | 1/2 | 2/2 | 9.0 | 33.55 | 5.22 | 1515.23 |

## Five fusion candidates, diagnostic score above 0.5

| Encoder | Check | First /2 | Top five /2 | False returns /3 | Median check | MiB |
|---|---|---|---|---|---|---|
| openclip | reranker | 1 | 1 | 1 | 566.38 | 4076.96 |
| openclip | instruct | 1 | 1 | 0 | 718.72 | 4176.74 |
| openclip | context | 1 | 1 | 0 | 654.05 | 4251.72 |
| 384 | reranker | 1 | 1 | 1 | 484.49 | 4076.96 |
| 384 | instruct | 2 | 2 | 0 | 530.06 | 4176.74 |
| 384 | context | 2 | 2 | 0 | 690.13 | 4251.72 |
| 512 | reranker | 2 | 2 | 1 | 526.42 | 4076.96 |
| 512 | instruct | 2 | 2 | 1 | 706.22 | 4176.74 |
| 512 | context | 2 | 2 | 1 | 750.64 | 4251.72 |
| qwen | reranker | 1 | 1 | 2 | 526.9 | 4076.96 |
| qwen | instruct | 1 | 1 | 1 | 732.59 | 4176.74 |
| qwen | context | 1 | 1 | 1 | 756.86 | 4251.72 |
| fg | reranker | 2 | 2 | 2 | 429.12 | 4076.96 |
| fg | instruct | 2 | 2 | 1 | 675.78 | 4176.74 |
| fg | context | 2 | 2 | 1 | 740.82 | 4251.72 |

## Raw recording through accepted search

| Encoder | Rerank | First /2 | False returns /3 | Index s | Sampled fps | Warm | Replay first | Replay warm | MiB |
|---|---|---|---|---|---|---|---|---|---|
| openclip | False | 2 | 0 | 124.71 | 0.72 | 112.36 | — | — | 4942.91 |
| openclip | True | 2 | 0 | 124.71 | 0.72 | 858.31 | 11415.71 | 625.35 | 4942.91 |
| 384 | False | 0 | 0 | 102.08 | 0.88 | 110.61 | — | — | 5079.47 |
| 384 | True | 2 | 0 | 102.08 | 0.88 | 595.06 | 13552.79 | 725.02 | 5079.47 |
| 512 | False | 0 | 0 | 111.44 | 0.81 | 110.09 | — | — | 5079.67 |
| 512 | True | 2 | 0 | 111.44 | 0.81 | 585.75 | 11811.14 | 571.69 | 5079.67 |
| qwen | False | 1 | 1 | 218.44 | 0.41 | 141.16 | — | — | 8382.8 |
| qwen | True | 1 | 1 | 218.44 | 0.41 | 5435.67 | 15442.58 | 10400.38 | 8382.8 |
| fg | False | 0 | 0 | 116.57 | 0.77 | 113.29 | — | — | 5735.79 |
| fg | True | 1 | 0 | 116.57 | 0.77 | 603.56 | 11910.51 | 597.16 | 5735.79 |

## Original crop transcription

| Reader | Exact /8 | Extra /13 | Median | Crops/s | MiB |
|---|---|---|---|---|---|
| ocr-v4 | 5 | 0 | 384.08 | 1.78 | CPU |
| ocr-small | 7 | 4 | 305.83 | 2.61 | CPU |
| ocr-medium | 6 | 2 | 1374.34 | 0.66 | CPU |
| ocr-qwen | 7 | 1 | 305.04 | 2.68 | 4095.3 |
| florence | 4 | 13 | 125.67 | 6.51 | 1122.94 |

## Reference matching

| Method | Wins /7 | Median | Pairs/s | MiB |
|---|---|---|---|---|
| sift-cpu | 5 | 22.44 | 41.94 | CPU |
| aliked-cuda | 7 | 69.37 | 8.86 | 1508.76 |
| lightglue-cuda | 7 | 183.15 | 4.94 | 1508.76 |
| roma-cpu | 6 | 46713.53 | 0.02 | CPU |
| roma-cuda | 6 | 1679.61 | 0.55 | 4357.05 |

## Unfamiliar objects

| Detector | Matched /10 | Unmatched | Median | Frames/s | MiB |
|---|---|---|---|---|---|
| dino | 6 | 70 | 382.04 | 2.61 | 1963.38 |
| owl | 4 | 0 | 295.94 | 3.38 | 779.41 |
| omdet | 8 | 63 | 77.88 | 11.63 | 581.58 |
| grounding-dino-tiny+sahi_640 | 8 | 249 | 2114.49 | 0.48 | 1963.38 |
| yoloe-11s-seg | 0 | 0 | 15.86 | 59.68 | 124.02 |
| yoloe-26s-seg | 0 | 0 | 23.61 | 42.5 | 129.95 |
| yolov8s-worldv2 | 0 | 0 | 14.14 | 67.84 | 108.61 |
| yolo11s-960 | 0 | 2 | 16.84 | 54.68 | 122.01 |
| yolo11s+sahi_512 | 0 | 11 | 101.33 | 9.79 | 110.57 |
| yolo11n-640 | 0 | 0 | 12.94 | 77.74 | 56.12 |
| yolo11m-640 | 0 | 2 | 16.16 | 56.74 | 159.46 |

## Exact explicit aliases at IoU 0.50

| Model | Matched /10 | Unmatched | Outside vocabulary | Pooled AP | Matched target IDs |
|---|---|---|---|---|---|
| dino | 2 | 33 | 41 | 0.03 | 0, 9 |
| owl | 2 | 2 | 0 | 0.15 | 0, 9 |
| omdet | 8 | 63 | 0 | 0.13 | 2, 1, 0, 9, 7, 4, 6, 5 |
| grounding-dino-tiny+sahi_640 | 3 | 104 | 150 | 0.03 | 0, 8, 9 |
| yoloe-11s-seg | 0 | 0 | 0 | 0.0 | none |
| yoloe-26s-seg | 0 | 0 | 0 | 0.0 | none |
| yolov8s-worldv2 | 0 | 0 | 0 | 0.0 | none |
| yolo11s-960 | 0 | 0 | 2 | 0.0 | none |
| yolo11s+sahi_512 | 0 | 0 | 11 | 0.0 | none |
| yolo11n-640 | 0 | 0 | 0 | 0.0 | none |
| yolo11m-640 | 0 | 0 | 2 | 0.0 | none |

Target IDs in strict.json. Dimensions in source pixels.

- 0 notebook 195 × 225 (clean_1080p_equiv)
- 1 textbook 215 × 260 (clean_multi_object_distractors)
- 2 textbook 215 × 260 (clean_multi_object_distractors)
- 3 earbud case 62 × 54 (clean_multi_object_distractors)
- 4 power bank 110 × 74 (clean_multi_object_distractors)
- 5 charger 92 × 64 (clean_multi_object_distractors)
- 6 wallet 118 × 72 (clean_multi_object_distractors)
- 7 notebook 72 × 84 (low_light_distant_blur_compressed)
- 8 earbud case 30 × 26 (low_light_distant_blur_compressed)
- 9 notebook 185 × 215 (clean_negative_distractors)

## Independent replay, ten warm searches

| Encoder | Median | Nearest-rank p95 | Replay MiB | Initial evictions | Time first /2 | Time top five /2 |
|---|---|---|---|---|---|---|
| openclip | 625.35 | 823.58 | 4881.27 | 0 | 2 | 2 |
| 384 | 725.02 | 850.5 | 5018.85 | 0 | 2 | 2 |
| 512 | 571.69 | 621.61 | 5019.14 | 0 | 2 | 2 |
| qwen | 10400.38 | 11539.41 | 4300.47 | 2 | 1 | 2 |
| fg | 597.16 | 708.9 | 5735.79 | 1 | 1 | 2 |

## Motion

| Method | Detected /4 | False /12 | Mean error px | Median | Pairs/s | MiB |
|---|---|---|---|---|---|---|
| farneback | 2 | 0 | 13.01 | 39.2 | 22.63 | CPU |
| raft | 2 | 0 | 8.31 | 40.76 | 15.39 | 188.72 |

SAM mask plus SigLIP 384 first hits out of 14 = 10.
