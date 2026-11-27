# EDA — WNUT-17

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
