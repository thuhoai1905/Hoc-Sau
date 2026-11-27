# Báo cáo nháp — Char-level representation trong NER trên WNUT-17 (Q1)

_Tự động sinh bởi src/report.py. Các câu 'diễn giải' chỉ là gợi ý máy móc; cần đọc lại._

## 1. Dữ liệu


Embedding vocab: C:\Users\ADMIN\Downloads\ner_q1\ner_q1\embeddings\glove.twitter.27B.100d.wnut.txt

|                            |    train |      dev |     test |
|:---------------------------|---------:|---------:|---------:|
| sentences                  |  3394    |  1009    |  1287    |
| tokens                     | 62730    | 15733    | 23394    |
| entities                   |  1975    |   836    |  1079    |
| entity_tokens              |  3160    |  1250    |  1740    |
| avg_sent_len               |    18.48 |    15.59 |    18.18 |
| max_sent_len               |    41    |    82    |   105    |
| avg_entity_len             |     1.6  |     1.5  |     1.61 |
| pct_sent_with_entity       |    36.2  |    62.2  |    53.5  |
| pct_entity_all_lower       |    10.9  |    23    |    18.8  |
| pct_entity_all_upper       |    12.3  |     6.8  |     6.9  |
| pct_sent_with_@user        |    46.5  |     0    |     0    |
| pct_sent_with_#            |    16.1  |     1.8  |     9.7  |
| pct_sent_with_url          |    26.2  |     0    |    37.8  |
| pct_sent_with_non_ascii    |     0    |     7.4  |    12.4  |
| pct_sent_with_elongation   |     4.1  |     3.1  |     2.3  |
| pct_tokens_all_lower       |    59.6  |    64.7  |    58.8  |
| bio_violations             |     0    |     0    |     0    |
| unique_entity_strings      |  1558    |   720    |   943    |
| pct_tokens_oov_emb         |     7.3  |     2.3  |     3.3  |
| pct_entity_tokens_oov_emb  |     6.9  |     9    |    15.2  |
| pct_tokens_oov_train       |   nan    |    13.7  |    19.4  |
| pct_entities_seen_in_train |   nan    |     3.1  |     1.9  |

## Loại entity

| type          |   train |   dev |   test |
|:--------------|--------:|------:|-------:|
| corporation   |     221 |    34 |     66 |
| creative-work |     140 |   105 |    142 |
| group         |     264 |    39 |    165 |
| location      |     548 |    74 |    150 |
| person        |     660 |   470 |    429 |
| product       |     142 |   114 |    127 |

## 2. Kích thước nhóm entity

| group          |   dev |   test |
|:---------------|------:|-------:|
| all            |   836 |   1079 |
| seen           |    26 |     20 |
| unseen         |   810 |   1059 |
| rare_k1        |    14 |     14 |
| rare_k2        |    20 |     18 |
| frequent       |     6 |      2 |
| unseen_partial |   253 |    278 |
| unseen_novel   |   557 |    781 |
| seen_anytype   |    31 |     24 |
| unseen_anytype |   805 |   1055 |
| oov_emb        |   111 |    257 |
| iv_emb         |   725 |    822 |
| oov_train      |   615 |    861 |
| iv_train       |   221 |    218 |
| rarew_1to2     |   146 |    154 |
| freqw_3plus    |    75 |     64 |

Lưu ý: tập test WNUT-17 được xây để gần như không trùng entity với train, nên nhóm `seen` rất nhỏ. Các so sánh chính dùng nhóm theo tần suất từ (`oov_train`, `rarew_1to2`, `freqw_3plus`), OOV embedding (`oov_emb`) và độ mới của entity (`unseen_novel` vs `unseen_partial`). So sánh seen/unseen đúng nghĩa nằm ở thí nghiệm phụ resplit (cuối báo cáo).


## 3–5. Kết quả trên test chính thức

### Kết quả tổng (test, trung bình qua seed)

| model              |   n_seeds |   precision_mean |   recall_mean |   f1_mean |   f1_std |   surface_f1_mean |   dev_f1_mean |
|:-------------------|----------:|-----------------:|--------------:|----------:|---------:|------------------:|--------------:|
| bertweet           |         3 |           0.6595 |        0.5230 |    0.5832 |   0.0034 |            0.5731 |        0.6776 |
| roberta            |         3 |           0.6607 |        0.4856 |    0.5597 |   0.0115 |            0.5438 |        0.6572 |
| word_char_cnn_case |         3 |           0.5416 |        0.3167 |    0.3991 |   0.0162 |            0.3797 |        0.5226 |
| canine             |         3 |           0.4530 |        0.3420 |    0.3892 |   0.0130 |            0.3849 |        0.4803 |
| byt5               |         3 |           0.4124 |        0.3652 |    0.3869 |   0.0116 |            0.3780 |        0.5219 |
| word_case          |         3 |           0.5683 |        0.2898 |    0.3821 |   0.0068 |            0.3635 |        0.5131 |
| word_char_lstm     |         3 |           0.5300 |        0.2987 |    0.3819 |   0.0101 |            0.3662 |        0.5268 |
| word_char_cnn      |         3 |           0.5183 |        0.2901 |    0.3710 |   0.0198 |            0.3598 |        0.5127 |
| word               |         3 |           0.4942 |        0.2595 |    0.3384 |   0.0116 |            0.3249 |        0.4859 |
| word_wide          |         3 |           0.4876 |        0.2539 |    0.3327 |   0.0076 |            0.3206 |        0.4819 |

### Recall theo nhóm

| group          |   n_gold |   bertweet |   byt5 |   canine |   roberta |   word |   word_case |   word_char_cnn |   word_char_cnn_case |   word_char_lstm |   word_wide |
|:---------------|---------:|-----------:|-------:|---------:|----------:|-------:|------------:|----------------:|---------------------:|-----------------:|------------:|
| all            |     1079 |      0.523 |  0.365 |    0.342 |     0.486 |  0.259 |       0.290 |           0.290 |                0.317 |            0.299 |       0.254 |
| frequent       |        2 |      0.500 |  0.500 |    0.667 |     0.833 |  1.000 |       0.667 |           0.833 |                1.000 |            0.833 |       1.000 |
| freqw_3plus    |       64 |      0.302 |  0.146 |    0.193 |     0.328 |  0.135 |       0.094 |           0.109 |                0.120 |            0.089 |       0.109 |
| iv_emb         |      822 |      0.551 |  0.376 |    0.377 |     0.524 |  0.322 |       0.358 |           0.357 |                0.387 |            0.367 |       0.315 |
| iv_train       |      218 |      0.489 |  0.321 |    0.341 |     0.489 |  0.266 |       0.294 |           0.269 |                0.306 |            0.295 |       0.268 |
| oov_emb        |      257 |      0.435 |  0.329 |    0.231 |     0.363 |  0.061 |       0.071 |           0.075 |                0.092 |            0.079 |       0.058 |
| oov_train      |      861 |      0.532 |  0.376 |    0.342 |     0.485 |  0.258 |       0.289 |           0.295 |                0.319 |            0.300 |       0.250 |
| rare_k1        |       14 |      0.929 |  0.929 |    0.786 |     0.857 |  0.905 |       0.714 |           0.881 |                0.881 |            0.738 |       0.905 |
| rare_k2        |       18 |      0.889 |  0.870 |    0.722 |     0.759 |  0.870 |       0.685 |           0.796 |                0.833 |            0.648 |       0.870 |
| rarew_1to2     |      154 |      0.567 |  0.394 |    0.403 |     0.556 |  0.320 |       0.377 |           0.335 |                0.383 |            0.381 |       0.333 |
| seen           |       20 |      0.850 |  0.833 |    0.717 |     0.767 |  0.883 |       0.683 |           0.800 |                0.850 |            0.667 |       0.883 |
| seen_anytype   |       24 |      0.819 |  0.736 |    0.653 |     0.764 |  0.819 |       0.625 |           0.722 |                0.764 |            0.583 |       0.764 |
| unseen         |     1059 |      0.517 |  0.356 |    0.335 |     0.480 |  0.248 |       0.282 |           0.280 |                0.307 |            0.292 |       0.242 |
| unseen_anytype |     1055 |      0.516 |  0.357 |    0.335 |     0.479 |  0.247 |       0.282 |           0.280 |                0.306 |            0.292 |       0.242 |
| unseen_novel   |      781 |      0.539 |  0.380 |    0.337 |     0.489 |  0.240 |       0.275 |           0.275 |                0.303 |            0.281 |       0.233 |
| unseen_partial |      278 |      0.454 |  0.289 |    0.329 |     0.457 |  0.270 |       0.302 |           0.295 |                0.318 |            0.323 |       0.266 |

![recall](results/recall_by_group.png)

### Kiểm định chính cho Q1: tương tác Δ(khó) − Δ(dễ), recall, bootstrap 95%

| A                  | B         | hard         | easy           |   n_hard |   n_easy |   delta_hard |   delta_easy |   interaction |   ci_low |   ci_high |      p | diễn giải                                                 |
|:-------------------|:----------|:-------------|:---------------|---------:|---------:|-------------:|-------------:|--------------:|---------:|----------:|-------:|:----------------------------------------------------------|
| word_char_cnn      | word      | oov_train    | iv_train       |      861 |      218 |       0.0376 |       0.0031 |        0.0345 |   0.0001 |    0.0673 | 0.0490 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| word_char_cnn      | word      | oov_emb      | iv_emb         |      257 |      822 |       0.0143 |       0.0357 |       -0.0214 |  -0.0469 |    0.0032 | 0.0890 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word      | rarew_1to2   | freqw_3plus    |      154 |       64 |       0.0152 |      -0.0260 |        0.0412 |  -0.0185 |    0.1070 | 0.1860 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word      | oov_train    | freqw_3plus    |      861 |       64 |       0.0376 |      -0.0260 |        0.0636 |   0.0080 |    0.1233 | 0.0190 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| word_char_cnn      | word      | unseen_novel | unseen_partial |      781 |      278 |       0.0354 |       0.0252 |        0.0102 |  -0.0234 |    0.0430 | 0.5120 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word      | unseen       | seen           |     1059 |       20 |       0.0327 |      -0.0833 |        0.1161 |  -0.0299 |    0.2837 | 0.1170 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word      | rare_k2      | frequent       |       18 |        2 |      -0.0741 |      -0.1667 |        0.0926 |  -0.2105 |    0.3684 | 0.7610 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_lstm     | word      | oov_train    | iv_train       |      861 |      218 |       0.0418 |       0.0291 |        0.0128 |  -0.0276 |    0.0511 | 0.5320 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_lstm     | word      | oov_emb      | iv_emb         |      257 |      822 |       0.0182 |       0.0458 |       -0.0277 |  -0.0563 |    0.0012 | 0.0590 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_lstm     | word      | rarew_1to2   | freqw_3plus    |      154 |       64 |       0.0606 |      -0.0469 |        0.1075 |   0.0432 |    0.1798 | 0.0030 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| word_char_lstm     | word      | oov_train    | freqw_3plus    |      861 |       64 |       0.0418 |      -0.0469 |        0.0887 |   0.0345 |    0.1498 | 0.0010 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| word_char_lstm     | word      | unseen_novel | unseen_partial |      781 |      278 |       0.0410 |       0.0528 |       -0.0118 |  -0.0488 |    0.0250 | 0.5220 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_lstm     | word      | unseen       | seen           |     1059 |       20 |       0.0441 |      -0.2167 |        0.2607 |   0.1235 |    0.4218 | 0.0000 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| word_char_lstm     | word      | rare_k2      | frequent       |       18 |        2 |      -0.2222 |      -0.1667 |       -0.0556 |  -0.3530 |    0.2105 | 0.6720 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word_wide | oov_train    | iv_train       |      861 |      218 |       0.0449 |       0.0015 |        0.0434 |   0.0048 |    0.0797 | 0.0230 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| word_char_cnn      | word_wide | oov_emb      | iv_emb         |      257 |      822 |       0.0169 |       0.0422 |       -0.0253 |  -0.0549 |    0.0041 | 0.1020 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word_wide | rarew_1to2   | freqw_3plus    |      154 |       64 |       0.0022 |       0.0000 |        0.0022 |  -0.0652 |    0.0752 | 0.9470 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word_wide | oov_train    | freqw_3plus    |      861 |       64 |       0.0449 |       0.0000 |        0.0449 |  -0.0144 |    0.1091 | 0.1300 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word_wide | unseen_novel | unseen_partial |      781 |      278 |       0.0418 |       0.0288 |        0.0130 |  -0.0239 |    0.0466 | 0.4660 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word_wide | unseen       | seen           |     1059 |       20 |       0.0384 |      -0.0833 |        0.1217 |  -0.0271 |    0.2876 | 0.0990 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word_wide | rare_k2      | frequent       |       18 |        2 |      -0.0741 |      -0.1667 |        0.0926 |  -0.2105 |    0.3684 | 0.7610 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | oov_train    | iv_train       |      861 |      218 |       0.0306 |       0.0122 |        0.0184 |  -0.0098 |    0.0457 | 0.1890 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | oov_emb      | iv_emb         |      257 |      822 |       0.0208 |       0.0288 |       -0.0080 |  -0.0287 |    0.0128 | 0.4070 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | rarew_1to2   | freqw_3plus    |      154 |       64 |       0.0065 |       0.0260 |       -0.0195 |  -0.0637 |    0.0194 | 0.3420 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | oov_train    | freqw_3plus    |      861 |       64 |       0.0306 |       0.0260 |        0.0045 |  -0.0299 |    0.0314 | 0.7410 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | unseen_novel | unseen_partial |      781 |      278 |       0.0273 |       0.0156 |        0.0117 |  -0.0168 |    0.0379 | 0.4240 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | unseen       | seen           |     1059 |       20 |       0.0242 |       0.1667 |       -0.1424 |  -0.3109 |    0.0088 | 0.0700 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | rare_k2      | frequent       |       18 |        2 |       0.1481 |       0.3333 |       -0.1852 |  -0.6267 |    0.2807 | 0.7550 | không đủ bằng chứng (CI chứa 0)                           |
| word_case          | word      | oov_train    | iv_train       |      861 |      218 |       0.0310 |       0.0275 |        0.0034 |  -0.0309 |    0.0383 | 0.8480 | không đủ bằng chứng (CI chứa 0)                           |
| word_case          | word      | oov_emb      | iv_emb         |      257 |      822 |       0.0104 |       0.0365 |       -0.0261 |  -0.0538 |    0.0007 | 0.0540 | không đủ bằng chứng (CI chứa 0)                           |
| word_case          | word      | rarew_1to2   | freqw_3plus    |      154 |       64 |       0.0563 |      -0.0417 |        0.0979 |   0.0472 |    0.1579 | 0.0000 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| word_case          | word      | oov_train    | freqw_3plus    |      861 |       64 |       0.0310 |      -0.0417 |        0.0726 |   0.0320 |    0.1260 | 0.0000 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| word_case          | word      | unseen_novel | unseen_partial |      781 |      278 |       0.0354 |       0.0324 |        0.0031 |  -0.0319 |    0.0377 | 0.8420 | không đủ bằng chứng (CI chứa 0)                           |
| word_case          | word      | unseen       | seen           |     1059 |       20 |       0.0346 |      -0.2000 |        0.2346 |   0.1137 |    0.3722 | 0.0000 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| word_case          | word      | rare_k2      | frequent       |       18 |        2 |      -0.1852 |      -0.3333 |        0.1481 |  -0.2879 |    0.5625 | 0.8030 | không đủ bằng chứng (CI chứa 0)                           |
| canine             | roberta   | oov_train    | iv_train       |      861 |      218 |      -0.1425 |      -0.1483 |        0.0058 |  -0.0519 |    0.0626 | 0.8850 | không đủ bằng chứng (CI chứa 0)                           |
| canine             | roberta   | oov_emb      | iv_emb         |      257 |      822 |      -0.1323 |      -0.1472 |        0.0149 |  -0.0451 |    0.0714 | 0.6460 | không đủ bằng chứng (CI chứa 0)                           |
| canine             | roberta   | rarew_1to2   | freqw_3plus    |      154 |       64 |      -0.1537 |      -0.1354 |       -0.0183 |  -0.1375 |    0.1019 | 0.7280 | không đủ bằng chứng (CI chứa 0)                           |
| canine             | roberta   | oov_train    | freqw_3plus    |      861 |       64 |      -0.1425 |      -0.1354 |       -0.0071 |  -0.1111 |    0.0953 | 0.8710 | không đủ bằng chứng (CI chứa 0)                           |
| canine             | roberta   | unseen_novel | unseen_partial |      781 |      278 |      -0.1515 |      -0.1283 |       -0.0232 |  -0.0747 |    0.0248 | 0.3270 | không đủ bằng chứng (CI chứa 0)                           |
| canine             | roberta   | unseen       | seen           |     1059 |       20 |      -0.1454 |      -0.0500 |       -0.0954 |  -0.3602 |    0.1637 | 0.4610 | không đủ bằng chứng (CI chứa 0)                           |
| canine             | roberta   | rare_k2      | frequent       |       18 |        2 |      -0.0370 |      -0.1667 |        0.1296 |  -0.2727 |    0.5000 | 0.6310 | không đủ bằng chứng (CI chứa 0)                           |
| byt5               | roberta   | oov_train    | iv_train       |      861 |      218 |      -0.1084 |      -0.1682 |        0.0598 |  -0.0027 |    0.1207 | 0.0570 | không đủ bằng chứng (CI chứa 0)                           |
| byt5               | roberta   | oov_emb      | iv_emb         |      257 |      822 |      -0.0337 |      -0.1476 |        0.1139 |   0.0517 |    0.1720 | 0.0000 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| byt5               | roberta   | rarew_1to2   | freqw_3plus    |      154 |       64 |      -0.1623 |      -0.1823 |        0.0200 |  -0.1086 |    0.1486 | 0.7850 | không đủ bằng chứng (CI chứa 0)                           |
| byt5               | roberta   | oov_train    | freqw_3plus    |      861 |       64 |      -0.1084 |      -0.1823 |        0.0739 |  -0.0407 |    0.1900 | 0.2240 | không đủ bằng chứng (CI chứa 0)                           |
| byt5               | roberta   | unseen_novel | unseen_partial |      781 |      278 |      -0.1084 |      -0.1679 |        0.0595 |   0.0022 |    0.1134 | 0.0410 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| byt5               | roberta   | unseen       | seen           |     1059 |       20 |      -0.1240 |       0.0667 |       -0.1907 |  -0.3992 |    0.0032 | 0.0530 | không đủ bằng chứng (CI chứa 0)                           |
| byt5               | roberta   | rare_k2      | frequent       |       18 |        2 |       0.1111 |      -0.3333 |        0.4444 |  -0.0513 |    0.9000 | 0.1280 | không đủ bằng chứng (CI chứa 0)                           |
| canine             | bertweet  | oov_train    | iv_train       |      861 |      218 |      -0.1893 |      -0.1483 |       -0.0410 |  -0.0945 |    0.0128 | 0.1410 | không đủ bằng chứng (CI chứa 0)                           |
| canine             | bertweet  | oov_emb      | iv_emb         |      257 |      822 |      -0.2036 |      -0.1740 |       -0.0297 |  -0.0974 |    0.0353 | 0.3670 | không đủ bằng chứng (CI chứa 0)                           |
| canine             | bertweet  | rarew_1to2   | freqw_3plus    |      154 |       64 |      -0.1645 |      -0.1094 |       -0.0551 |  -0.1586 |    0.0527 | 0.2860 | không đủ bằng chứng (CI chứa 0)                           |
| canine             | bertweet  | oov_train    | freqw_3plus    |      861 |       64 |      -0.1893 |      -0.1094 |       -0.0799 |  -0.1714 |    0.0210 | 0.1140 | không đủ bằng chứng (CI chứa 0)                           |
| canine             | bertweet  | unseen_novel | unseen_partial |      781 |      278 |      -0.2019 |      -0.1259 |       -0.0760 |  -0.1305 |   -0.0250 | 0.0050 | NGƯỢC giả thuyết (Δ ở nhóm dễ lớn hơn, CI không chứa 0)   |
| canine             | bertweet  | unseen       | seen           |     1059 |       20 |      -0.1819 |      -0.1333 |       -0.0486 |  -0.2001 |    0.1253 | 0.5270 | không đủ bằng chứng (CI chứa 0)                           |
| canine             | bertweet  | rare_k2      | frequent       |       18 |        2 |      -0.1667 |       0.1667 |       -0.3333 |  -0.6190 |   -0.0454 | 0.0210 | NGƯỢC giả thuyết (Δ ở nhóm dễ lớn hơn, CI không chứa 0)   |
| byt5               | bertweet  | oov_train    | iv_train       |      861 |      218 |      -0.1552 |      -0.1682 |        0.0129 |  -0.0434 |    0.0686 | 0.6520 | không đủ bằng chứng (CI chứa 0)                           |
| byt5               | bertweet  | oov_emb      | iv_emb         |      257 |      822 |      -0.1051 |      -0.1744 |        0.0693 |   0.0107 |    0.1225 | 0.0110 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| byt5               | bertweet  | rarew_1to2   | freqw_3plus    |      154 |       64 |      -0.1732 |      -0.1562 |       -0.0169 |  -0.1295 |    0.1080 | 0.7430 | không đủ bằng chứng (CI chứa 0)                           |
| byt5               | bertweet  | oov_train    | freqw_3plus    |      861 |       64 |      -0.1552 |      -0.1562 |        0.0010 |  -0.1013 |    0.1132 | 0.9940 | không đủ bằng chứng (CI chứa 0)                           |
| byt5               | bertweet  | unseen_novel | unseen_partial |      781 |      278 |      -0.1588 |      -0.1655 |        0.0067 |  -0.0462 |    0.0613 | 0.8310 | không đủ bằng chứng (CI chứa 0)                           |
| byt5               | bertweet  | unseen       | seen           |     1059 |       20 |      -0.1605 |      -0.0167 |       -0.1439 |  -0.2405 |   -0.0182 | 0.0220 | NGƯỢC giả thuyết (Δ ở nhóm dễ lớn hơn, CI không chứa 0)   |
| byt5               | bertweet  | rare_k2      | frequent       |       18 |        2 |      -0.0185 |       0.0000 |       -0.0185 |  -0.1556 |    0.0877 | 0.9040 | không đủ bằng chứng (CI chứa 0)                           |
| bertweet           | roberta   | oov_train    | iv_train       |      861 |      218 |       0.0468 |       0.0000 |        0.0468 |   0.0005 |    0.0927 | 0.0490 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| bertweet           | roberta   | oov_emb      | iv_emb         |      257 |      822 |       0.0713 |       0.0268 |        0.0446 |  -0.0100 |    0.0962 | 0.0990 | không đủ bằng chứng (CI chứa 0)                           |
| bertweet           | roberta   | rarew_1to2   | freqw_3plus    |      154 |       64 |       0.0108 |      -0.0260 |        0.0369 |  -0.0572 |    0.1334 | 0.4660 | không đủ bằng chứng (CI chứa 0)                           |
| bertweet           | roberta   | oov_train    | freqw_3plus    |      861 |       64 |       0.0468 |      -0.0260 |        0.0729 |  -0.0188 |    0.1618 | 0.1240 | không đủ bằng chứng (CI chứa 0)                           |
| bertweet           | roberta   | unseen_novel | unseen_partial |      781 |      278 |       0.0504 |      -0.0024 |        0.0528 |   0.0101 |    0.0961 | 0.0170 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| bertweet           | roberta   | unseen       | seen           |     1059 |       20 |       0.0365 |       0.0833 |       -0.0468 |  -0.2469 |    0.1496 | 0.6450 | không đủ bằng chứng (CI chứa 0)                           |
| bertweet           | roberta   | rare_k2      | frequent       |       18 |        2 |       0.1296 |      -0.3333 |        0.4630 |  -0.0196 |    0.9216 | 0.0790 | không đủ bằng chứng (CI chứa 0)                           |

### Δ recall theo nhóm (A − B)

| A                  | B         | group          |   n_gold |   A_score |   B_score |   delta |   ci_low |   ci_high |      p |   p_holm |
|:-------------------|:----------|:---------------|---------:|----------:|----------:|--------:|---------:|----------:|-------:|---------:|
| word_char_cnn      | word      | all            |     1079 |    0.2901 |    0.2595 |  0.0306 |   0.0173 |    0.0451 | 0.0000 | nan      |
| word_char_cnn      | word      | seen           |       20 |    0.8000 |    0.8833 | -0.0833 |  -0.2500 |    0.0667 | 0.3190 |   1.0000 |
| word_char_cnn      | word      | unseen         |     1059 |    0.2805 |    0.2477 |  0.0327 |   0.0192 |    0.0470 | 0.0000 |   0.0000 |
| word_char_cnn      | word      | rare_k1        |       14 |    0.8810 |    0.9048 | -0.0238 |  -0.2143 |    0.1404 | 0.9770 |   1.0000 |
| word_char_cnn      | word      | rare_k2        |       18 |    0.7963 |    0.8704 | -0.0741 |  -0.2502 |    0.0889 | 0.4400 |   1.0000 |
| word_char_cnn      | word      | frequent       |        2 |    0.8333 |    1.0000 | -0.1667 |  -0.3333 |    0.0000 | 0.7110 |   1.0000 |
| word_char_cnn      | word      | unseen_partial |      278 |    0.2950 |    0.2698 |  0.0252 |  -0.0013 |    0.0543 | 0.0750 |   0.7500 |
| word_char_cnn      | word      | unseen_novel   |      781 |    0.2753 |    0.2399 |  0.0354 |   0.0202 |    0.0525 | 0.0000 |   0.0000 |
| word_char_cnn      | word      | seen_anytype   |       24 |    0.7222 |    0.8194 | -0.0972 |  -0.2501 |    0.0370 | 0.1850 |   1.0000 |
| word_char_cnn      | word      | unseen_anytype |     1055 |    0.2803 |    0.2468 |  0.0335 |   0.0199 |    0.0478 | 0.0000 |   0.0000 |
| word_char_cnn      | word      | oov_emb        |      257 |    0.0752 |    0.0610 |  0.0143 |  -0.0046 |    0.0318 | 0.1670 |   1.0000 |
| word_char_cnn      | word      | iv_emb         |      822 |    0.3573 |    0.3216 |  0.0357 |   0.0189 |    0.0537 | 0.0000 |   0.0000 |
| word_char_cnn      | word      | oov_train      |      861 |    0.2954 |    0.2578 |  0.0376 |   0.0218 |    0.0543 | 0.0000 |   0.0000 |
| word_char_cnn      | word      | iv_train       |      218 |    0.2691 |    0.2661 |  0.0031 |  -0.0255 |    0.0342 | 0.8320 |   1.0000 |
| word_char_cnn      | word      | rarew_1to2     |      154 |    0.3355 |    0.3203 |  0.0152 |  -0.0161 |    0.0510 | 0.3860 |   1.0000 |
| word_char_cnn      | word      | freqw_3plus    |       64 |    0.1094 |    0.1354 | -0.0260 |  -0.0857 |    0.0250 | 0.4090 |   1.0000 |
| word_char_lstm     | word      | all            |     1079 |    0.2987 |    0.2595 |  0.0392 |   0.0245 |    0.0549 | 0.0000 | nan      |
| word_char_lstm     | word      | seen           |       20 |    0.6667 |    0.8833 | -0.2167 |  -0.3810 |   -0.0833 | 0.0040 |   0.0280 |
| word_char_lstm     | word      | unseen         |     1059 |    0.2918 |    0.2477 |  0.0441 |   0.0297 |    0.0598 | 0.0000 |   0.0000 |
| word_char_lstm     | word      | rare_k1        |       14 |    0.7381 |    0.9048 | -0.1667 |  -0.3492 |   -0.0278 | 0.0360 |   0.1800 |
| word_char_lstm     | word      | rare_k2        |       18 |    0.6481 |    0.8704 | -0.2222 |  -0.4048 |   -0.0741 | 0.0060 |   0.0360 |
| word_char_lstm     | word      | frequent       |        2 |    0.8333 |    1.0000 | -0.1667 |  -0.3333 |    0.0000 | 0.7110 |   0.7110 |
| word_char_lstm     | word      | unseen_partial |      278 |    0.3225 |    0.2698 |  0.0528 |   0.0216 |    0.0871 | 0.0010 |   0.0090 |
| word_char_lstm     | word      | unseen_novel   |      781 |    0.2808 |    0.2399 |  0.0410 |   0.0241 |    0.0590 | 0.0000 |   0.0000 |
| word_char_lstm     | word      | seen_anytype   |       24 |    0.5833 |    0.8194 | -0.2361 |  -0.3750 |   -0.1111 | 0.0000 |   0.0000 |
| word_char_lstm     | word      | unseen_anytype |     1055 |    0.2923 |    0.2468 |  0.0455 |   0.0307 |    0.0614 | 0.0000 |   0.0000 |
| word_char_lstm     | word      | oov_emb        |      257 |    0.0791 |    0.0610 |  0.0182 |  -0.0042 |    0.0384 | 0.1140 |   0.3080 |
| word_char_lstm     | word      | iv_emb         |      822 |    0.3674 |    0.3216 |  0.0458 |   0.0278 |    0.0656 | 0.0000 |   0.0000 |
| word_char_lstm     | word      | oov_train      |      861 |    0.2997 |    0.2578 |  0.0418 |   0.0255 |    0.0592 | 0.0000 |   0.0000 |
| word_char_lstm     | word      | iv_train       |      218 |    0.2951 |    0.2661 |  0.0291 |  -0.0044 |    0.0673 | 0.0990 |   0.3080 |
| word_char_lstm     | word      | rarew_1to2     |      154 |    0.3810 |    0.3203 |  0.0606 |   0.0207 |    0.1083 | 0.0010 |   0.0090 |
| word_char_lstm     | word      | freqw_3plus    |       64 |    0.0885 |    0.1354 | -0.0469 |  -0.1045 |    0.0042 | 0.0770 |   0.3080 |
| word_char_cnn      | word_wide | all            |     1079 |    0.2901 |    0.2539 |  0.0361 |   0.0201 |    0.0517 | 0.0000 | nan      |
| word_char_cnn      | word_wide | seen           |       20 |    0.8000 |    0.8833 | -0.0833 |  -0.2500 |    0.0667 | 0.3190 |   1.0000 |
| word_char_cnn      | word_wide | unseen         |     1059 |    0.2805 |    0.2421 |  0.0384 |   0.0223 |    0.0539 | 0.0000 |   0.0000 |
| word_char_cnn      | word_wide | rare_k1        |       14 |    0.8810 |    0.9048 | -0.0238 |  -0.2143 |    0.1404 | 0.9770 |   1.0000 |
| word_char_cnn      | word_wide | rare_k2        |       18 |    0.7963 |    0.8704 | -0.0741 |  -0.2502 |    0.0889 | 0.4400 |   1.0000 |
| word_char_cnn      | word_wide | frequent       |        2 |    0.8333 |    1.0000 | -0.1667 |  -0.3333 |    0.0000 | 0.7110 |   1.0000 |
| word_char_cnn      | word_wide | unseen_partial |      278 |    0.2950 |    0.2662 |  0.0288 |  -0.0023 |    0.0623 | 0.0710 |   0.7100 |
| word_char_cnn      | word_wide | unseen_novel   |      781 |    0.2753 |    0.2335 |  0.0418 |   0.0241 |    0.0593 | 0.0000 |   0.0000 |
| word_char_cnn      | word_wide | seen_anytype   |       24 |    0.7222 |    0.7639 | -0.0417 |  -0.1961 |    0.0889 | 0.6490 |   1.0000 |
| word_char_cnn      | word_wide | unseen_anytype |     1055 |    0.2803 |    0.2423 |  0.0379 |   0.0220 |    0.0532 | 0.0000 |   0.0000 |
| word_char_cnn      | word_wide | oov_emb        |      257 |    0.0752 |    0.0584 |  0.0169 |  -0.0040 |    0.0383 | 0.1370 |   1.0000 |
| word_char_cnn      | word_wide | iv_emb         |      822 |    0.3573 |    0.3151 |  0.0422 |   0.0218 |    0.0621 | 0.0000 |   0.0000 |
| word_char_cnn      | word_wide | oov_train      |      861 |    0.2954 |    0.2505 |  0.0449 |   0.0268 |    0.0618 | 0.0000 |   0.0000 |
| word_char_cnn      | word_wide | iv_train       |      218 |    0.2691 |    0.2676 |  0.0015 |  -0.0302 |    0.0338 | 0.9350 |   1.0000 |
| word_char_cnn      | word_wide | rarew_1to2     |      154 |    0.3355 |    0.3333 |  0.0022 |  -0.0368 |    0.0423 | 0.9240 |   1.0000 |
| word_char_cnn      | word_wide | freqw_3plus    |       64 |    0.1094 |    0.1094 |  0.0000 |  -0.0622 |    0.0556 | 1.0000 |   1.0000 |
| word_char_cnn_case | word_case | all            |     1079 |    0.3167 |    0.2898 |  0.0269 |   0.0156 |    0.0383 | 0.0000 | nan      |
| word_char_cnn_case | word_case | seen           |       20 |    0.8500 |    0.6833 |  0.1667 |   0.0175 |    0.3333 | 0.0380 |   0.3420 |
| word_char_cnn_case | word_case | unseen         |     1059 |    0.3066 |    0.2823 |  0.0242 |   0.0131 |    0.0356 | 0.0000 |   0.0000 |
| word_char_cnn_case | word_case | rare_k1        |       14 |    0.8810 |    0.7143 |  0.1667 |  -0.0371 |    0.3889 | 0.1470 |   0.7350 |
| word_char_cnn_case | word_case | rare_k2        |       18 |    0.8333 |    0.6852 |  0.1481 |  -0.0152 |    0.3182 | 0.0960 |   0.5760 |
| word_char_cnn_case | word_case | frequent       |        2 |    1.0000 |    0.6667 |  0.3333 |   0.0000 |    0.6667 | 0.7110 |   1.0000 |
| word_char_cnn_case | word_case | unseen_partial |      278 |    0.3177 |    0.3022 |  0.0156 |  -0.0080 |    0.0412 | 0.2140 |   0.8560 |
| word_char_cnn_case | word_case | unseen_novel   |      781 |    0.3026 |    0.2753 |  0.0273 |   0.0148 |    0.0399 | 0.0000 |   0.0000 |
| word_char_cnn_case | word_case | seen_anytype   |       24 |    0.7639 |    0.6250 |  0.1389 |   0.0139 |    0.2754 | 0.0380 |   0.3420 |
| word_char_cnn_case | word_case | unseen_anytype |     1055 |    0.3065 |    0.2821 |  0.0243 |   0.0132 |    0.0358 | 0.0000 |   0.0000 |
| word_char_cnn_case | word_case | oov_emb        |      257 |    0.0921 |    0.0713 |  0.0208 |   0.0040 |    0.0386 | 0.0160 |   0.1600 |
| word_char_cnn_case | word_case | iv_emb         |      822 |    0.3869 |    0.3581 |  0.0288 |   0.0147 |    0.0427 | 0.0000 |   0.0000 |
| word_char_cnn_case | word_case | oov_train      |      861 |    0.3194 |    0.2888 |  0.0306 |   0.0177 |    0.0442 | 0.0000 |   0.0000 |
| word_char_cnn_case | word_case | iv_train       |      218 |    0.3058 |    0.2936 |  0.0122 |  -0.0113 |    0.0364 | 0.3210 |   0.9630 |
| word_char_cnn_case | word_case | rarew_1to2     |      154 |    0.3831 |    0.3766 |  0.0065 |  -0.0260 |    0.0377 | 0.7150 |   1.0000 |
| word_char_cnn_case | word_case | freqw_3plus    |       64 |    0.1198 |    0.0938 |  0.0260 |   0.0046 |    0.0580 | 0.0410 |   0.3420 |
| word_case          | word      | all            |     1079 |    0.2898 |    0.2595 |  0.0303 |   0.0165 |    0.0443 | 0.0000 | nan      |
| word_case          | word      | seen           |       20 |    0.6833 |    0.8833 | -0.2000 |  -0.3333 |   -0.0784 | 0.0010 |   0.0080 |
| word_case          | word      | unseen         |     1059 |    0.2823 |    0.2477 |  0.0346 |   0.0206 |    0.0491 | 0.0000 |   0.0000 |
| word_case          | word      | rare_k1        |       14 |    0.7143 |    0.9048 | -0.1905 |  -0.3337 |   -0.0556 | 0.0080 |   0.0480 |
| word_case          | word      | rare_k2        |       18 |    0.6852 |    0.8704 | -0.1852 |  -0.3333 |   -0.0667 | 0.0010 |   0.0080 |
| word_case          | word      | frequent       |        2 |    0.6667 |    1.0000 | -0.3333 |  -0.6667 |    0.0000 | 0.7110 |   0.7600 |
| word_case          | word      | unseen_partial |      278 |    0.3022 |    0.2698 |  0.0324 |   0.0021 |    0.0623 | 0.0430 |   0.2100 |
| word_case          | word      | unseen_novel   |      781 |    0.2753 |    0.2399 |  0.0354 |   0.0204 |    0.0520 | 0.0000 |   0.0000 |
| word_case          | word      | seen_anytype   |       24 |    0.6250 |    0.8194 | -0.1944 |  -0.3158 |   -0.0933 | 0.0000 |   0.0000 |
| word_case          | word      | unseen_anytype |     1055 |    0.2821 |    0.2468 |  0.0354 |   0.0213 |    0.0499 | 0.0000 |   0.0000 |
| word_case          | word      | oov_emb        |      257 |    0.0713 |    0.0610 |  0.0104 |  -0.0108 |    0.0317 | 0.3800 |   0.7600 |
| word_case          | word      | iv_emb         |      822 |    0.3581 |    0.3216 |  0.0365 |   0.0196 |    0.0546 | 0.0000 |   0.0000 |
| word_case          | word      | oov_train      |      861 |    0.2888 |    0.2578 |  0.0310 |   0.0151 |    0.0481 | 0.0000 |   0.0000 |
| word_case          | word      | iv_train       |      218 |    0.2936 |    0.2661 |  0.0275 |  -0.0000 |    0.0577 | 0.0690 |   0.2100 |
| word_case          | word      | rarew_1to2     |      154 |    0.3766 |    0.3203 |  0.0563 |   0.0211 |    0.0931 | 0.0000 |   0.0000 |
| word_case          | word      | freqw_3plus    |       64 |    0.0938 |    0.1354 | -0.0417 |  -0.0920 |   -0.0049 | 0.0420 |   0.2100 |
| canine             | roberta   | all            |     1079 |    0.3420 |    0.4856 | -0.1437 |  -0.1694 |   -0.1178 | 0.0000 | nan      |
| canine             | roberta   | seen           |       20 |    0.7167 |    0.7667 | -0.0500 |  -0.3111 |    0.2143 | 0.7340 |   1.0000 |
| canine             | roberta   | unseen         |     1059 |    0.3349 |    0.4803 | -0.1454 |  -0.1719 |   -0.1195 | 0.0000 |   0.0000 |
| canine             | roberta   | rare_k1        |       14 |    0.7857 |    0.8571 | -0.0714 |  -0.4000 |    0.2500 | 0.8140 |   1.0000 |
| canine             | roberta   | rare_k2        |       18 |    0.7222 |    0.7593 | -0.0370 |  -0.3175 |    0.2632 | 0.8720 |   1.0000 |
| canine             | roberta   | frequent       |        2 |    0.6667 |    0.8333 | -0.1667 |  -0.3333 |    0.0000 | 0.7110 |   1.0000 |
| canine             | roberta   | unseen_partial |      278 |    0.3285 |    0.4568 | -0.1283 |  -0.1693 |   -0.0833 | 0.0000 |   0.0000 |
| canine             | roberta   | unseen_novel   |      781 |    0.3372 |    0.4887 | -0.1515 |  -0.1826 |   -0.1228 | 0.0000 |   0.0000 |
| canine             | roberta   | seen_anytype   |       24 |    0.6528 |    0.7639 | -0.1111 |  -0.3500 |    0.1282 | 0.3610 |   1.0000 |
| canine             | roberta   | unseen_anytype |     1055 |    0.3349 |    0.4793 | -0.1444 |  -0.1711 |   -0.1186 | 0.0000 |   0.0000 |
| canine             | roberta   | oov_emb        |      257 |    0.2309 |    0.3632 | -0.1323 |  -0.1834 |   -0.0827 | 0.0000 |   0.0000 |
| canine             | roberta   | iv_emb         |      822 |    0.3767 |    0.5239 | -0.1472 |  -0.1789 |   -0.1171 | 0.0000 |   0.0000 |
| canine             | roberta   | oov_train      |      861 |    0.3422 |    0.4847 | -0.1425 |  -0.1709 |   -0.1147 | 0.0000 |   0.0000 |
| canine             | roberta   | iv_train       |      218 |    0.3410 |    0.4893 | -0.1483 |  -0.2009 |   -0.0955 | 0.0000 |   0.0000 |
| canine             | roberta   | rarew_1to2     |      154 |    0.4026 |    0.5563 | -0.1537 |  -0.2151 |   -0.0946 | 0.0000 |   0.0000 |
| canine             | roberta   | freqw_3plus    |       64 |    0.1927 |    0.3281 | -0.1354 |  -0.2327 |   -0.0294 | 0.0140 |   0.0840 |
| byt5               | roberta   | all            |     1079 |    0.3652 |    0.4856 | -0.1205 |  -0.1472 |   -0.0935 | 0.0000 | nan      |
| byt5               | roberta   | seen           |       20 |    0.8333 |    0.7667 |  0.0667 |  -0.1228 |    0.2778 | 0.5960 |   1.0000 |
| byt5               | roberta   | unseen         |     1059 |    0.3563 |    0.4803 | -0.1240 |  -0.1505 |   -0.0967 | 0.0000 |   0.0000 |
| byt5               | roberta   | rare_k1        |       14 |    0.9286 |    0.8571 |  0.0714 |  -0.1282 |    0.3056 | 0.6270 |   1.0000 |
| byt5               | roberta   | rare_k2        |       18 |    0.8704 |    0.7593 |  0.1111 |  -0.0833 |    0.3333 | 0.3320 |   1.0000 |
| byt5               | roberta   | frequent       |        2 |    0.5000 |    0.8333 | -0.3333 |  -0.6667 |    0.0000 | 0.7110 |   1.0000 |
| byt5               | roberta   | unseen_partial |      278 |    0.2890 |    0.4568 | -0.1679 |  -0.2139 |   -0.1194 | 0.0000 |   0.0000 |
| byt5               | roberta   | unseen_novel   |      781 |    0.3803 |    0.4887 | -0.1084 |  -0.1389 |   -0.0780 | 0.0000 |   0.0000 |
| byt5               | roberta   | seen_anytype   |       24 |    0.7361 |    0.7639 | -0.0278 |  -0.2361 |    0.1667 | 0.8150 |   1.0000 |
| byt5               | roberta   | unseen_anytype |     1055 |    0.3567 |    0.4793 | -0.1226 |  -0.1489 |   -0.0959 | 0.0000 |   0.0000 |
| byt5               | roberta   | oov_emb        |      257 |    0.3294 |    0.3632 | -0.0337 |  -0.0849 |    0.0152 | 0.1880 |   1.0000 |
| byt5               | roberta   | iv_emb         |      822 |    0.3763 |    0.5239 | -0.1476 |  -0.1788 |   -0.1172 | 0.0000 |   0.0000 |
| byt5               | roberta   | oov_train      |      861 |    0.3763 |    0.4847 | -0.1084 |  -0.1385 |   -0.0795 | 0.0000 |   0.0000 |
| byt5               | roberta   | iv_train       |      218 |    0.3211 |    0.4893 | -0.1682 |  -0.2238 |   -0.1128 | 0.0000 |   0.0000 |
| byt5               | roberta   | rarew_1to2     |      154 |    0.3939 |    0.5563 | -0.1623 |  -0.2274 |   -0.0980 | 0.0000 |   0.0000 |
| byt5               | roberta   | freqw_3plus    |       64 |    0.1458 |    0.3281 | -0.1823 |  -0.2917 |   -0.0704 | 0.0000 |   0.0000 |
| canine             | bertweet  | all            |     1079 |    0.3420 |    0.5230 | -0.1810 |  -0.2072 |   -0.1547 | 0.0000 | nan      |
| canine             | bertweet  | seen           |       20 |    0.7167 |    0.8500 | -0.1333 |  -0.3030 |    0.0108 | 0.1030 |   0.3090 |
| canine             | bertweet  | unseen         |     1059 |    0.3349 |    0.5168 | -0.1819 |  -0.2085 |   -0.1554 | 0.0000 |   0.0000 |
| canine             | bertweet  | rare_k1        |       14 |    0.7857 |    0.9286 | -0.1429 |  -0.3542 |    0.0333 | 0.1850 |   0.3700 |
| canine             | bertweet  | rare_k2        |       18 |    0.7222 |    0.8889 | -0.1667 |  -0.3492 |   -0.0135 | 0.0500 |   0.2000 |
| canine             | bertweet  | frequent       |        2 |    0.6667 |    0.5000 |  0.1667 |   0.0000 |    0.3333 | 0.7110 |   0.7110 |
| canine             | bertweet  | unseen_partial |      278 |    0.3285 |    0.4544 | -0.1259 |  -0.1710 |   -0.0797 | 0.0000 |   0.0000 |
| canine             | bertweet  | unseen_novel   |      781 |    0.3372 |    0.5391 | -0.2019 |  -0.2315 |   -0.1713 | 0.0000 |   0.0000 |
| canine             | bertweet  | seen_anytype   |       24 |    0.6528 |    0.8194 | -0.1667 |  -0.3200 |   -0.0317 | 0.0200 |   0.1000 |
| canine             | bertweet  | unseen_anytype |     1055 |    0.3349 |    0.5163 | -0.1814 |  -0.2080 |   -0.1546 | 0.0000 |   0.0000 |
| canine             | bertweet  | oov_emb        |      257 |    0.2309 |    0.4345 | -0.2036 |  -0.2655 |   -0.1414 | 0.0000 |   0.0000 |
| canine             | bertweet  | iv_emb         |      822 |    0.3767 |    0.5507 | -0.1740 |  -0.2025 |   -0.1470 | 0.0000 |   0.0000 |
| canine             | bertweet  | oov_train      |      861 |    0.3422 |    0.5316 | -0.1893 |  -0.2179 |   -0.1590 | 0.0000 |   0.0000 |
| canine             | bertweet  | iv_train       |      218 |    0.3410 |    0.4893 | -0.1483 |  -0.1972 |   -0.1007 | 0.0000 |   0.0000 |
| canine             | bertweet  | rarew_1to2     |      154 |    0.4026 |    0.5671 | -0.1645 |  -0.2206 |   -0.1118 | 0.0000 |   0.0000 |
| canine             | bertweet  | freqw_3plus    |       64 |    0.1927 |    0.3021 | -0.1094 |  -0.2055 |   -0.0226 | 0.0090 |   0.0540 |
| byt5               | bertweet  | all            |     1079 |    0.3652 |    0.5230 | -0.1579 |  -0.1841 |   -0.1309 | 0.0000 | nan      |
| byt5               | bertweet  | seen           |       20 |    0.8333 |    0.8500 | -0.0167 |  -0.1389 |    0.0770 | 0.9040 |   1.0000 |
| byt5               | bertweet  | unseen         |     1059 |    0.3563 |    0.5168 | -0.1605 |  -0.1878 |   -0.1333 | 0.0000 |   0.0000 |
| byt5               | bertweet  | rare_k1        |       14 |    0.9286 |    0.9286 |  0.0000 |  -0.1250 |    0.1001 | 1.0000 |   1.0000 |
| byt5               | bertweet  | rare_k2        |       18 |    0.8704 |    0.8889 | -0.0185 |  -0.1556 |    0.0877 | 0.9040 |   1.0000 |
| byt5               | bertweet  | frequent       |        2 |    0.5000 |    0.5000 |  0.0000 |   0.0000 |    0.0000 | 1.0000 |   1.0000 |
| byt5               | bertweet  | unseen_partial |      278 |    0.2890 |    0.4544 | -0.1655 |  -0.2112 |   -0.1188 | 0.0000 |   0.0000 |
| byt5               | bertweet  | unseen_novel   |      781 |    0.3803 |    0.5391 | -0.1588 |  -0.1896 |   -0.1276 | 0.0000 |   0.0000 |
| byt5               | bertweet  | seen_anytype   |       24 |    0.7361 |    0.8194 | -0.0833 |  -0.2222 |    0.0318 | 0.2250 |   1.0000 |
| byt5               | bertweet  | unseen_anytype |     1055 |    0.3567 |    0.5163 | -0.1596 |  -0.1861 |   -0.1331 | 0.0000 |   0.0000 |
| byt5               | bertweet  | oov_emb        |      257 |    0.3294 |    0.4345 | -0.1051 |  -0.1549 |   -0.0592 | 0.0000 |   0.0000 |
| byt5               | bertweet  | iv_emb         |      822 |    0.3763 |    0.5507 | -0.1744 |  -0.2048 |   -0.1438 | 0.0000 |   0.0000 |
| byt5               | bertweet  | oov_train      |      861 |    0.3763 |    0.5316 | -0.1552 |  -0.1831 |   -0.1270 | 0.0000 |   0.0000 |
| byt5               | bertweet  | iv_train       |      218 |    0.3211 |    0.4893 | -0.1682 |  -0.2204 |   -0.1170 | 0.0000 |   0.0000 |
| byt5               | bertweet  | rarew_1to2     |      154 |    0.3939 |    0.5671 | -0.1732 |  -0.2334 |   -0.1158 | 0.0000 |   0.0000 |
| byt5               | bertweet  | freqw_3plus    |       64 |    0.1458 |    0.3021 | -0.1562 |  -0.2667 |   -0.0531 | 0.0000 |   0.0000 |
| bertweet           | roberta   | all            |     1079 |    0.5230 |    0.4856 |  0.0374 |   0.0159 |    0.0590 | 0.0020 | nan      |
| bertweet           | roberta   | seen           |       20 |    0.8500 |    0.7667 |  0.0833 |  -0.1113 |    0.2834 | 0.4590 |   1.0000 |
| bertweet           | roberta   | unseen         |     1059 |    0.5168 |    0.4803 |  0.0365 |   0.0151 |    0.0579 | 0.0020 |   0.0260 |
| bertweet           | roberta   | rare_k1        |       14 |    0.9286 |    0.8571 |  0.0714 |  -0.1111 |    0.2779 | 0.5660 |   1.0000 |
| bertweet           | roberta   | rare_k2        |       18 |    0.8889 |    0.7593 |  0.1296 |  -0.0769 |    0.3333 | 0.2320 |   1.0000 |
| bertweet           | roberta   | frequent       |        2 |    0.5000 |    0.8333 | -0.3333 |  -0.6667 |    0.0000 | 0.7110 |   1.0000 |
| bertweet           | roberta   | unseen_partial |      278 |    0.4544 |    0.4568 | -0.0024 |  -0.0407 |    0.0356 | 0.9610 |   1.0000 |
| bertweet           | roberta   | unseen_novel   |      781 |    0.5391 |    0.4887 |  0.0504 |   0.0260 |    0.0752 | 0.0000 |   0.0000 |
| bertweet           | roberta   | seen_anytype   |       24 |    0.8194 |    0.7639 |  0.0556 |  -0.1111 |    0.2308 | 0.5700 |   1.0000 |
| bertweet           | roberta   | unseen_anytype |     1055 |    0.5163 |    0.4793 |  0.0370 |   0.0155 |    0.0586 | 0.0020 |   0.0260 |
| bertweet           | roberta   | oov_emb        |      257 |    0.4345 |    0.3632 |  0.0713 |   0.0219 |    0.1196 | 0.0050 |   0.0550 |
| bertweet           | roberta   | iv_emb         |      822 |    0.5507 |    0.5239 |  0.0268 |   0.0043 |    0.0490 | 0.0270 |   0.2700 |
| bertweet           | roberta   | oov_train      |      861 |    0.5316 |    0.4847 |  0.0468 |   0.0226 |    0.0712 | 0.0010 |   0.0140 |
| bertweet           | roberta   | iv_train       |      218 |    0.4893 |    0.4893 |  0.0000 |  -0.0394 |    0.0417 | 1.0000 |   1.0000 |
| bertweet           | roberta   | rarew_1to2     |      154 |    0.5671 |    0.5563 |  0.0108 |  -0.0314 |    0.0563 | 0.6360 |   1.0000 |
| bertweet           | roberta   | freqw_3plus    |       64 |    0.3021 |    0.3281 | -0.0260 |  -0.1111 |    0.0618 | 0.6050 |   1.0000 |

### F1 theo loại entity

| type          |   bertweet |   byt5 |   canine |   roberta |   word |   word_case |   word_char_cnn |   word_char_cnn_case |   word_char_lstm |   word_wide |
|:--------------|-----------:|-------:|---------:|----------:|-------:|------------:|----------------:|---------------------:|-----------------:|------------:|
| corporation   |      0.409 |  0.082 |    0.089 |     0.485 |  0.099 |       0.119 |           0.177 |                0.179 |            0.169 |       0.108 |
| creative-work |      0.450 |  0.038 |    0.164 |     0.402 |  0.057 |       0.107 |           0.098 |                0.106 |            0.125 |       0.074 |
| group         |      0.407 |  0.004 |    0.227 |     0.389 |  0.156 |       0.163 |           0.194 |                0.212 |            0.221 |       0.137 |
| location      |      0.647 |  0.353 |    0.486 |     0.629 |  0.411 |       0.480 |           0.422 |                0.489 |            0.407 |       0.403 |
| person        |      0.764 |  0.697 |    0.598 |     0.721 |  0.520 |       0.563 |           0.553 |                0.571 |            0.557 |       0.516 |
| product       |      0.178 |  0.035 |    0.139 |     0.238 |  0.075 |       0.079 |           0.103 |                0.141 |            0.152 |       0.055 |


### Phân tích lỗi: byt5_vs_roberta

| feature            |   A_only |   B_only |   n_gold_with_feature |   net_A_minus_B |
|:-------------------|---------:|---------:|----------------------:|----------------:|
| non_ascii          |        0 |        0 |                    11 |               0 |
| elongation         |        0 |        0 |                     2 |               0 |
| type=location      |       18 |       18 |                   150 |               0 |
| all_lower          |       24 |       26 |                   203 |              -2 |
| hashtag            |        3 |        6 |                    53 |              -3 |
| type=person        |       43 |       48 |                   429 |              -5 |
| mention            |       24 |       31 |                   179 |              -7 |
| has_digit          |        0 |       12 |                    49 |             -12 |
| has_oov_emb_token  |       25 |       38 |                   257 |             -13 |
| type=product       |        0 |       25 |                   127 |             -25 |
| all_upper          |        2 |       28 |                    68 |             -26 |
| type=corporation   |        0 |       26 |                    66 |             -26 |
| type=creative-work |        0 |       48 |                   142 |             -48 |
| type=group         |        0 |       50 |                   165 |             -50 |
| multi_token        |       10 |       74 |                   361 |             -64 |
| unseen_novel       |       51 |      152 |                   781 |            -101 |
| oov_train          |       53 |      163 |                   861 |            -110 |
| title_case         |       35 |      150 |                   726 |            -115 |

| system   | group          |    n |   correct |   wrong_type |   boundary |   missed |
|:---------|:---------------|-----:|----------:|-------------:|-----------:|---------:|
| byt5     | all            | 1079 |       375 |          167 |        135 |      402 |
| byt5     | unseen_novel   |  781 |       283 |          146 |         53 |      299 |
| byt5     | unseen_partial |  278 |        76 |           21 |         81 |      100 |
| byt5     | oov_train      |  861 |       308 |          146 |        103 |      304 |
| byt5     | iv_train       |  218 |        67 |           21 |         32 |       98 |
| byt5     | oov_emb        |  257 |        79 |           52 |         23 |      103 |
| byt5     | iv_emb         |  822 |       296 |          115 |        112 |      299 |
| byt5     | spurious_total |  158 |       nan |          nan |        nan |      nan |
| roberta  | all            | 1079 |       529 |           76 |         78 |      396 |
| roberta  | unseen_novel   |  781 |       384 |           62 |         32 |      303 |
| roberta  | unseen_partial |  278 |       131 |           12 |         46 |       89 |
| roberta  | oov_train      |  861 |       418 |           65 |         68 |      310 |
| roberta  | iv_train       |  218 |       111 |           11 |         10 |       86 |
| roberta  | oov_emb        |  257 |        92 |           10 |         15 |      140 |
| roberta  | iv_emb         |  822 |       437 |           66 |         63 |      256 |
| roberta  | spurious_total |   88 |       nan |          nan |        nan |      nan |


### Phân tích lỗi: canine_vs_roberta

| feature            |   A_only |   B_only |   n_gold_with_feature |   net_A_minus_B |
|:-------------------|---------:|---------:|----------------------:|----------------:|
| non_ascii          |        0 |        0 |                    11 |               0 |
| elongation         |        0 |        0 |                     2 |               0 |
| hashtag            |        4 |        8 |                    53 |              -4 |
| has_digit          |        4 |       10 |                    49 |              -6 |
| type=product       |        6 |       20 |                   127 |             -14 |
| all_lower          |       16 |       31 |                   203 |             -15 |
| all_upper          |        1 |       20 |                    68 |             -19 |
| type=location      |        7 |       32 |                   150 |             -25 |
| type=corporation   |        0 |       26 |                    66 |             -26 |
| type=creative-work |        5 |       32 |                   142 |             -27 |
| type=group         |        3 |       33 |                   165 |             -30 |
| mention            |       11 |       46 |                   179 |             -35 |
| has_oov_emb_token  |       17 |       56 |                   257 |             -39 |
| multi_token        |       13 |       65 |                   361 |             -52 |
| type=person        |       26 |       89 |                   429 |             -63 |
| title_case         |       29 |      169 |                   726 |            -140 |
| unseen_novel       |       30 |      176 |                   781 |            -146 |
| oov_train          |       39 |      185 |                   861 |            -146 |

| system   | group          |    n |   correct |   wrong_type |   boundary |   missed |
|:---------|:---------------|-----:|----------:|-------------:|-----------:|---------:|
| canine   | all            | 1079 |       344 |          133 |        119 |      483 |
| canine   | unseen_novel   |  781 |       238 |          110 |         50 |      383 |
| canine   | unseen_partial |  278 |        92 |           22 |         69 |       95 |
| canine   | oov_train      |  861 |       272 |          110 |         97 |      382 |
| canine   | iv_train       |  218 |        72 |           23 |         22 |      101 |
| canine   | oov_emb        |  257 |        53 |           34 |         17 |      153 |
| canine   | iv_emb         |  822 |       291 |           99 |        102 |      330 |
| canine   | spurious_total |  127 |       nan |          nan |        nan |      nan |
| roberta  | all            | 1079 |       529 |           76 |         78 |      396 |
| roberta  | unseen_novel   |  781 |       384 |           62 |         32 |      303 |
| roberta  | unseen_partial |  278 |       131 |           12 |         46 |       89 |
| roberta  | oov_train      |  861 |       418 |           65 |         68 |      310 |
| roberta  | iv_train       |  218 |       111 |           11 |         10 |       86 |
| roberta  | oov_emb        |  257 |        92 |           10 |         15 |      140 |
| roberta  | iv_emb         |  822 |       437 |           66 |         63 |      256 |
| roberta  | spurious_total |   88 |       nan |          nan |        nan |      nan |


### Phân tích lỗi: word_char_cnn_vs_word

| feature            |   A_only |   B_only |   n_gold_with_feature |   net_A_minus_B |
|:-------------------|---------:|---------:|----------------------:|----------------:|
| title_case         |       89 |       14 |                   726 |              75 |
| oov_train          |       88 |       18 |                   861 |              70 |
| unseen_novel       |       73 |       19 |                   781 |              54 |
| type=person        |       43 |       15 |                   429 |              28 |
| multi_token        |       28 |        7 |                   361 |              21 |
| type=location      |       24 |        8 |                   150 |              16 |
| type=group         |       17 |        2 |                   165 |              15 |
| has_oov_emb_token  |       13 |        2 |                   257 |              11 |
| type=creative-work |       10 |        0 |                   142 |              10 |
| all_upper          |       11 |        1 |                    68 |              10 |
| type=product       |        5 |        0 |                   127 |               5 |
| hashtag            |        7 |        2 |                    53 |               5 |
| type=corporation   |        6 |        2 |                    66 |               4 |
| mention            |        7 |        3 |                   179 |               4 |
| has_digit          |        1 |        0 |                    49 |               1 |
| non_ascii          |        0 |        0 |                    11 |               0 |
| elongation         |        0 |        0 |                     2 |               0 |
| all_lower          |        4 |        9 |                   203 |              -5 |

| system        | group          |    n |   correct |   wrong_type |   boundary |   missed |
|:--------------|:---------------|-----:|----------:|-------------:|-----------:|---------:|
| word_char_cnn | all            | 1079 |       336 |          101 |        108 |      534 |
| word_char_cnn | unseen_novel   |  781 |       230 |           77 |         54 |      420 |
| word_char_cnn | unseen_partial |  278 |        89 |           24 |         54 |      111 |
| word_char_cnn | oov_train      |  861 |       273 |           85 |         84 |      419 |
| word_char_cnn | iv_train       |  218 |        63 |           16 |         24 |      115 |
| word_char_cnn | oov_emb        |  257 |        23 |           13 |         12 |      209 |
| word_char_cnn | iv_emb         |  822 |       313 |           88 |         96 |      325 |
| word_char_cnn | spurious_total |   97 |       nan |          nan |        nan |      nan |
| word          | all            | 1079 |       258 |           52 |         79 |      690 |
| word          | unseen_novel   |  781 |       176 |           39 |         35 |      531 |
| word          | unseen_partial |  278 |        66 |           13 |         44 |      155 |
| word          | oov_train      |  861 |       203 |           41 |         63 |      554 |
| word          | iv_train       |  218 |        55 |           11 |         16 |      136 |
| word          | oov_emb        |  257 |        12 |            3 |          6 |      236 |
| word          | iv_emb         |  822 |       246 |           49 |         73 |      454 |
| word          | spurious_total |   78 |       nan |          nan |        nan |      nan |


### Phân tích lỗi: word_char_lstm_vs_word

| feature            |   A_only |   B_only |   n_gold_with_feature |   net_A_minus_B |
|:-------------------|---------:|---------:|----------------------:|----------------:|
| title_case         |       96 |       13 |                   726 |              83 |
| oov_train          |       89 |       21 |                   861 |              68 |
| unseen_novel       |       75 |       21 |                   781 |              54 |
| type=person        |       43 |       15 |                   429 |              28 |
| multi_token        |       31 |       11 |                   361 |              20 |
| type=group         |       22 |        4 |                   165 |              18 |
| type=creative-work |       12 |        0 |                   142 |              12 |
| all_upper          |       10 |        1 |                    68 |               9 |
| type=product       |        9 |        0 |                   127 |               9 |
| has_oov_emb_token  |       12 |        3 |                   257 |               9 |
| type=location      |       18 |       11 |                   150 |               7 |
| type=corporation   |        7 |        0 |                    66 |               7 |
| hashtag            |        6 |        0 |                    53 |               6 |
| has_digit          |        2 |        0 |                    49 |               2 |
| non_ascii          |        2 |        0 |                    11 |               2 |
| elongation         |        0 |        0 |                     2 |               0 |
| mention            |        4 |        4 |                   179 |               0 |
| all_lower          |        4 |       12 |                   203 |              -8 |

| system         | group          |    n |   correct |   wrong_type |   boundary |   missed |
|:---------------|:---------------|-----:|----------:|-------------:|-----------:|---------:|
| word_char_lstm | all            | 1079 |       339 |          120 |         94 |      526 |
| word_char_lstm | unseen_novel   |  781 |       230 |           97 |         43 |      411 |
| word_char_lstm | unseen_partial |  278 |        94 |           23 |         50 |      111 |
| word_char_lstm | oov_train      |  861 |       271 |          104 |         77 |      409 |
| word_char_lstm | iv_train       |  218 |        68 |           16 |         17 |      117 |
| word_char_lstm | oov_emb        |  257 |        21 |           40 |         10 |      186 |
| word_char_lstm | iv_emb         |  822 |       318 |           80 |         84 |      340 |
| word_char_lstm | spurious_total |  109 |       nan |          nan |        nan |      nan |
| word           | all            | 1079 |       258 |           52 |         79 |      690 |
| word           | unseen_novel   |  781 |       176 |           39 |         35 |      531 |
| word           | unseen_partial |  278 |        66 |           13 |         44 |      155 |
| word           | oov_train      |  861 |       203 |           41 |         63 |      554 |
| word           | iv_train       |  218 |        55 |           11 |         16 |      136 |
| word           | oov_emb        |  257 |        12 |            3 |          6 |      236 |
| word           | iv_emb         |  822 |       246 |           49 |         73 |      454 |
| word           | spurious_total |   78 |       nan |          nan |        nan |      nan |


## Thí nghiệm phụ: resplit (test = 20% train giữ lại, có nhóm seen thật)

### Kết quả tổng (test, trung bình qua seed)

| model              |   n_seeds |   precision_mean |   recall_mean |   f1_mean |   f1_std |   surface_f1_mean |   dev_f1_mean |
|:-------------------|----------:|-----------------:|--------------:|----------:|---------:|------------------:|--------------:|
| word_case          |         3 |           0.6216 |        0.5666 |    0.5928 |   0.0095 |            0.5751 |        0.5163 |
| word_char_cnn_case |         3 |           0.5924 |        0.5755 |    0.5837 |   0.0192 |            0.5609 |        0.5087 |
| word_char_cnn      |         3 |           0.5758 |        0.5764 |    0.5755 |   0.0179 |            0.5577 |        0.5059 |
| word               |         3 |           0.6327 |        0.5112 |    0.5645 |   0.0094 |            0.5513 |        0.4774 |

### Recall theo nhóm

| group          |   n_gold |   word |   word_case |   word_char_cnn |   word_char_cnn_case |
|:---------------|---------:|-------:|------------:|----------------:|---------------------:|
| all            |      373 |  0.511 |       0.567 |           0.576 |                0.576 |
| frequent       |       35 |  0.895 |       0.914 |           0.952 |                0.943 |
| freqw_3plus    |       66 |  0.667 |       0.707 |           0.768 |                0.737 |
| iv_emb         |      339 |  0.544 |       0.595 |           0.608 |                0.608 |
| iv_train       |      155 |  0.598 |       0.652 |           0.688 |                0.682 |
| oov_emb        |       34 |  0.186 |       0.284 |           0.265 |                0.255 |
| oov_train      |      218 |  0.450 |       0.506 |           0.497 |                0.500 |
| rare_k1        |       47 |  0.624 |       0.730 |           0.773 |                0.766 |
| rare_k2        |       69 |  0.691 |       0.783 |           0.821 |                0.807 |
| rarew_1to2     |       89 |  0.547 |       0.610 |           0.629 |                0.640 |
| seen           |      104 |  0.760 |       0.827 |           0.865 |                0.853 |
| seen_anytype   |      105 |  0.752 |       0.819 |           0.857 |                0.844 |
| unseen         |      269 |  0.415 |       0.466 |           0.465 |                0.468 |
| unseen_anytype |      268 |  0.417 |       0.468 |           0.466 |                0.470 |
| unseen_novel   |      173 |  0.426 |       0.505 |           0.482 |                0.493 |
| unseen_partial |       96 |  0.396 |       0.396 |           0.434 |                0.424 |


### Kiểm định chính cho Q1: tương tác Δ(khó) − Δ(dễ), recall, bootstrap 95%

| A                  | B         | hard         | easy           |   n_hard |   n_easy |   delta_hard |   delta_easy |   interaction |   ci_low |   ci_high |      p | diễn giải                                                 |
|:-------------------|:----------|:-------------|:---------------|---------:|---------:|-------------:|-------------:|--------------:|---------:|----------:|-------:|:----------------------------------------------------------|
| word_char_cnn      | word      | oov_train    | iv_train       |      218 |      155 |       0.0474 |       0.0903 |       -0.0429 |  -0.1050 |    0.0165 | 0.1540 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word      | oov_emb      | iv_emb         |       34 |      339 |       0.0784 |       0.0639 |        0.0145 |  -0.0643 |    0.0988 | 0.7860 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word      | rarew_1to2   | freqw_3plus    |       89 |       66 |       0.0824 |       0.1010 |       -0.0186 |  -0.1221 |    0.0805 | 0.7060 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word      | oov_train    | freqw_3plus    |      218 |       66 |       0.0474 |       0.1010 |       -0.0536 |  -0.1324 |    0.0201 | 0.1600 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word      | unseen_novel | unseen_partial |      173 |       96 |       0.0559 |       0.0382 |        0.0177 |  -0.0505 |    0.0839 | 0.6320 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word      | unseen       | seen           |      269 |      104 |       0.0496 |       0.1058 |       -0.0562 |  -0.1307 |    0.0127 | 0.1360 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn      | word      | rare_k2      | frequent       |       69 |       35 |       0.1304 |       0.0571 |        0.0733 |  -0.0501 |    0.1932 | 0.2260 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | oov_train    | iv_train       |      218 |      155 |      -0.0061 |       0.0301 |       -0.0362 |  -0.0791 |    0.0066 | 0.0950 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | oov_emb      | iv_emb         |       34 |      339 |      -0.0294 |       0.0128 |       -0.0422 |  -0.1304 |    0.0431 | 0.3400 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | rarew_1to2   | freqw_3plus    |       89 |       66 |       0.0300 |       0.0303 |       -0.0003 |  -0.0597 |    0.0565 | 0.9800 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | oov_train    | freqw_3plus    |      218 |       66 |      -0.0061 |       0.0303 |       -0.0364 |  -0.0855 |    0.0098 | 0.1260 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | unseen_novel | unseen_partial |      173 |       96 |      -0.0116 |       0.0278 |       -0.0393 |  -0.1004 |    0.0194 | 0.1960 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | unseen       | seen           |      269 |      104 |       0.0025 |       0.0256 |       -0.0232 |  -0.0663 |    0.0178 | 0.2810 | không đủ bằng chứng (CI chứa 0)                           |
| word_char_cnn_case | word_case | rare_k2      | frequent       |       69 |       35 |       0.0242 |       0.0286 |       -0.0044 |  -0.0712 |    0.0570 | 0.9280 | không đủ bằng chứng (CI chứa 0)                           |
| word_case          | word      | oov_train    | iv_train       |      218 |      155 |       0.0566 |       0.0538 |        0.0028 |  -0.0530 |    0.0609 | 0.9600 | không đủ bằng chứng (CI chứa 0)                           |
| word_case          | word      | oov_emb      | iv_emb         |       34 |      339 |       0.0980 |       0.0511 |        0.0469 |  -0.0363 |    0.1299 | 0.2760 | không đủ bằng chứng (CI chứa 0)                           |
| word_case          | word      | rarew_1to2   | freqw_3plus    |       89 |       66 |       0.0637 |       0.0404 |        0.0233 |  -0.0652 |    0.1133 | 0.6240 | không đủ bằng chứng (CI chứa 0)                           |
| word_case          | word      | oov_train    | freqw_3plus    |      218 |       66 |       0.0566 |       0.0404 |        0.0162 |  -0.0557 |    0.0885 | 0.6700 | không đủ bằng chứng (CI chứa 0)                           |
| word_case          | word      | unseen_novel | unseen_partial |      173 |       96 |       0.0790 |       0.0000 |        0.0790 |   0.0158 |    0.1386 | 0.0170 | ủng hộ giả thuyết (Δ ở nhóm khó lớn hơn, CI không chứa 0) |
| word_case          | word      | unseen       | seen           |      269 |      104 |       0.0508 |       0.0673 |       -0.0165 |  -0.0823 |    0.0519 | 0.6070 | không đủ bằng chứng (CI chứa 0)                           |
| word_case          | word      | rare_k2      | frequent       |       69 |       35 |       0.0918 |       0.0190 |        0.0727 |  -0.0514 |    0.1961 | 0.2430 | không đủ bằng chứng (CI chứa 0)                           |

### Δ recall theo nhóm (A − B)

| A                  | B         | group          |   n_gold |   A_score |   B_score |   delta |   ci_low |   ci_high |      p |   p_holm |
|:-------------------|:----------|:---------------|---------:|----------:|----------:|--------:|---------:|----------:|-------:|---------:|
| word_char_cnn      | word      | all            |      373 |    0.5764 |    0.5112 |  0.0652 |   0.0339 |    0.0967 | 0.0000 | nan      |
| word_char_cnn      | word      | seen           |      104 |    0.8654 |    0.7596 |  0.1058 |   0.0407 |    0.1727 | 0.0000 |   0.0000 |
| word_char_cnn      | word      | unseen         |      269 |    0.4647 |    0.4151 |  0.0496 |   0.0157 |    0.0833 | 0.0060 |   0.0480 |
| word_char_cnn      | word      | rare_k1        |       47 |    0.7730 |    0.6241 |  0.1489 |   0.0310 |    0.2656 | 0.0130 |   0.0650 |
| word_char_cnn      | word      | rare_k2        |       69 |    0.8213 |    0.6908 |  0.1304 |   0.0395 |    0.2192 | 0.0020 |   0.0220 |
| word_char_cnn      | word      | frequent       |       35 |    0.9524 |    0.8952 |  0.0571 |  -0.0208 |    0.1398 | 0.2030 |   0.4060 |
| word_char_cnn      | word      | unseen_partial |       96 |    0.4340 |    0.3958 |  0.0382 |  -0.0217 |    0.0968 | 0.2390 |   0.4060 |
| word_char_cnn      | word      | unseen_novel   |      173 |    0.4817 |    0.4258 |  0.0559 |   0.0176 |    0.0950 | 0.0010 |   0.0120 |
| word_char_cnn      | word      | seen_anytype   |      105 |    0.8571 |    0.7524 |  0.1048 |   0.0407 |    0.1712 | 0.0000 |   0.0000 |
| word_char_cnn      | word      | unseen_anytype |      268 |    0.4664 |    0.4167 |  0.0498 |   0.0158 |    0.0833 | 0.0060 |   0.0480 |
| word_char_cnn      | word      | oov_emb        |       34 |    0.2647 |    0.1863 |  0.0784 |   0.0000 |    0.1563 | 0.0560 |   0.1680 |
| word_char_cnn      | word      | iv_emb         |      339 |    0.6077 |    0.5438 |  0.0639 |   0.0324 |    0.0981 | 0.0000 |   0.0000 |
| word_char_cnn      | word      | oov_train      |      218 |    0.4969 |    0.4495 |  0.0474 |   0.0136 |    0.0815 | 0.0090 |   0.0540 |
| word_char_cnn      | word      | iv_train       |      155 |    0.6882 |    0.5978 |  0.0903 |   0.0383 |    0.1437 | 0.0020 |   0.0220 |
| word_char_cnn      | word      | rarew_1to2     |       89 |    0.6292 |    0.5468 |  0.0824 |   0.0065 |    0.1569 | 0.0380 |   0.1520 |
| word_char_cnn      | word      | freqw_3plus    |       66 |    0.7677 |    0.6667 |  0.1010 |   0.0348 |    0.1746 | 0.0030 |   0.0270 |
| word_char_cnn_case | word_case | all            |      373 |    0.5755 |    0.5666 |  0.0089 |  -0.0139 |    0.0308 | 0.4410 | nan      |
| word_char_cnn_case | word_case | seen           |      104 |    0.8526 |    0.8269 |  0.0256 |  -0.0058 |    0.0598 | 0.1350 |   1.0000 |
| word_char_cnn_case | word_case | unseen         |      269 |    0.4684 |    0.4659 |  0.0025 |  -0.0266 |    0.0287 | 0.8620 |   1.0000 |
| word_char_cnn_case | word_case | rare_k1        |       47 |    0.7660 |    0.7305 |  0.0355 |  -0.0202 |    0.0968 | 0.2820 |   1.0000 |
| word_char_cnn_case | word_case | rare_k2        |       69 |    0.8068 |    0.7826 |  0.0242 |  -0.0167 |    0.0690 | 0.3190 |   1.0000 |
| word_char_cnn_case | word_case | frequent       |       35 |    0.9429 |    0.9143 |  0.0286 |  -0.0155 |    0.0811 | 0.3450 |   1.0000 |
| word_char_cnn_case | word_case | unseen_partial |       96 |    0.4236 |    0.3958 |  0.0278 |  -0.0201 |    0.0753 | 0.2810 |   1.0000 |
| word_char_cnn_case | word_case | unseen_novel   |      173 |    0.4933 |    0.5048 | -0.0116 |  -0.0471 |    0.0230 | 0.5540 |   1.0000 |
| word_char_cnn_case | word_case | seen_anytype   |      105 |    0.8444 |    0.8190 |  0.0254 |  -0.0058 |    0.0593 | 0.1350 |   1.0000 |
| word_char_cnn_case | word_case | unseen_anytype |      268 |    0.4701 |    0.4677 |  0.0025 |  -0.0266 |    0.0287 | 0.8620 |   1.0000 |
| word_char_cnn_case | word_case | oov_emb        |       34 |    0.2549 |    0.2843 | -0.0294 |  -0.1140 |    0.0494 | 0.5650 |   1.0000 |
| word_char_cnn_case | word_case | iv_emb         |      339 |    0.6077 |    0.5949 |  0.0128 |  -0.0112 |    0.0356 | 0.2990 |   1.0000 |
| word_char_cnn_case | word_case | oov_train      |      218 |    0.5000 |    0.5061 | -0.0061 |  -0.0385 |    0.0244 | 0.7300 |   1.0000 |
| word_char_cnn_case | word_case | iv_train       |      155 |    0.6817 |    0.6516 |  0.0301 |   0.0000 |    0.0618 | 0.0620 |   0.9300 |
| word_char_cnn_case | word_case | rarew_1to2     |       89 |    0.6404 |    0.6105 |  0.0300 |  -0.0157 |    0.0754 | 0.2320 |   1.0000 |
| word_char_cnn_case | word_case | freqw_3plus    |       66 |    0.7374 |    0.7071 |  0.0303 |  -0.0038 |    0.0686 | 0.1180 |   1.0000 |
| word_case          | word      | all            |      373 |    0.5666 |    0.5112 |  0.0554 |   0.0250 |    0.0844 | 0.0020 | nan      |
| word_case          | word      | seen           |      104 |    0.8269 |    0.7596 |  0.0673 |   0.0062 |    0.1261 | 0.0410 |   0.2870 |
| word_case          | word      | unseen         |      269 |    0.4659 |    0.4151 |  0.0508 |   0.0183 |    0.0830 | 0.0010 |   0.0140 |
| word_case          | word      | rare_k1        |       47 |    0.7305 |    0.6241 |  0.1064 |   0.0000 |    0.2111 | 0.0610 |   0.3050 |
| word_case          | word      | rare_k2        |       69 |    0.7826 |    0.6908 |  0.0918 |   0.0115 |    0.1647 | 0.0240 |   0.2160 |
| word_case          | word      | frequent       |       35 |    0.9143 |    0.8952 |  0.0190 |  -0.0857 |    0.1163 | 0.7380 |   1.0000 |
| word_case          | word      | unseen_partial |       96 |    0.3958 |    0.3958 |  0.0000 |  -0.0444 |    0.0442 | 1.0000 |   1.0000 |
| word_case          | word      | unseen_novel   |      173 |    0.5048 |    0.4258 |  0.0790 |   0.0365 |    0.1214 | 0.0000 |   0.0000 |
| word_case          | word      | seen_anytype   |      105 |    0.8190 |    0.7524 |  0.0667 |   0.0061 |    0.1257 | 0.0410 |   0.2870 |
| word_case          | word      | unseen_anytype |      268 |    0.4677 |    0.4167 |  0.0510 |   0.0184 |    0.0833 | 0.0010 |   0.0140 |
| word_case          | word      | oov_emb        |       34 |    0.2843 |    0.1863 |  0.0980 |   0.0238 |    0.1747 | 0.0090 |   0.0900 |
| word_case          | word      | iv_emb         |      339 |    0.5949 |    0.5438 |  0.0511 |   0.0187 |    0.0836 | 0.0030 |   0.0360 |
| word_case          | word      | oov_train      |      218 |    0.5061 |    0.4495 |  0.0566 |   0.0187 |    0.0938 | 0.0030 |   0.0360 |
| word_case          | word      | iv_train       |      155 |    0.6516 |    0.5978 |  0.0538 |   0.0069 |    0.0972 | 0.0250 |   0.2160 |
| word_case          | word      | rarew_1to2     |       89 |    0.6105 |    0.5468 |  0.0637 |   0.0000 |    0.1261 | 0.0630 |   0.3050 |
| word_case          | word      | freqw_3plus    |       66 |    0.7071 |    0.6667 |  0.0404 |  -0.0228 |    0.1063 | 0.2170 |   0.6510 |

### F1 theo loại entity

| type          |   word |   word_case |   word_char_cnn |   word_char_cnn_case |
|:--------------|-------:|------------:|----------------:|---------------------:|
| corporation   |  0.571 |       0.580 |           0.588 |                0.582 |
| creative-work |  0.129 |       0.090 |           0.144 |                0.110 |
| group         |  0.320 |       0.405 |           0.342 |                0.438 |
| location      |  0.585 |       0.642 |           0.614 |                0.601 |
| person        |  0.691 |       0.733 |           0.722 |                0.713 |
| product       |  0.055 |       0.053 |           0.048 |                0.069 |


## 6. Kết luận Q1

_(Viết sau khi đọc các bảng trên: char-level giúp ở nhóm nào, mô hình nào, mức độ, có ý nghĩa thống kê không; hạn chế: một dataset, nhỏ, một ngôn ngữ.)_
