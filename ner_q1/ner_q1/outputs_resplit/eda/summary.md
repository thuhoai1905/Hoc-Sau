# EDA — WNUT-17

Embedding vocab: C:\Users\ADMIN\Downloads\ner_q1\ner_q1\embeddings\glove.twitter.27B.100d.wnut.txt

|                            |    train |      dev |     test |
|:---------------------------|---------:|---------:|---------:|
| sentences                  |  2716    |  1009    |   678    |
| tokens                     | 50117    | 15733    | 12613    |
| entities                   |  1602    |   836    |   373    |
| entity_tokens              |  2558    |  1250    |   602    |
| avg_sent_len               |    18.45 |    15.59 |    18.6  |
| max_sent_len               |    41    |    82    |    39    |
| avg_entity_len             |     1.6  |     1.5  |     1.61 |
| pct_sent_with_entity       |    36.8  |    62.2  |    33.6  |
| pct_entity_all_lower       |    10.7  |    23    |    11.8  |
| pct_entity_all_upper       |    12.1  |     6.8  |    12.9  |
| pct_sent_with_@user        |    46.3  |     0    |    47.3  |
| pct_sent_with_#            |    16.1  |     1.8  |    16.5  |
| pct_sent_with_url          |    25.8  |     0    |    27.7  |
| pct_sent_with_non_ascii    |     0    |     7.4  |     0    |
| pct_sent_with_elongation   |     4.4  |     3.1  |     3.1  |
| pct_tokens_all_lower       |    59.8  |    64.7  |    58.9  |
| bio_violations             |     0    |     0    |     0    |
| unique_entity_strings      |  1297    |   720    |   336    |
| pct_tokens_oov_emb         |     7.2  |     2.3  |     7.7  |
| pct_entity_tokens_oov_emb  |     7.2  |     9    |     6    |
| pct_tokens_oov_train       |   nan    |    14.6  |    16.9  |
| pct_entities_seen_in_train |   nan    |     2.4  |    27.9  |

## Loại entity

| type          |   train |   dev |   test |
|:--------------|--------:|------:|-------:|
| corporation   |     180 |    34 |     41 |
| creative-work |     117 |   105 |     23 |
| group         |     222 |    39 |     42 |
| location      |     445 |    74 |    103 |
| person        |     519 |   470 |    141 |
| product       |     119 |   114 |     23 |
