# Astromer MACHO v2 — Roman Open Universe Classification

## Setup
- **Model**: `data/weights/pt_macho_v2_2025` (Astromer v2, pre-trained on MACHO)
- **Features**: one mean-pooled Astromer embedding per passband (R, Z, Y, J), concatenated → 1024-dim vector
- **Classifier**: Ridge classifier (alpha=1, closed-form), StandardScaler
- **Split**: 60 % train / 20 % val / 20 % test (stratified)
- **Dataset**: 64,343 objects, 11 classes

## Results

| Set | Accuracy |
|-----|----------|
| Validation | 0.8897 |
| Test | 0.8890 |
| Test (balanced) | 0.3493 |

## Per-class report (test set)

```
              precision    recall  f1-score   support

         AGN      1.000     0.429     0.600        28
        CCSN      0.891     0.958     0.923      7836
   Fixed_mag      0.865     0.847     0.856        98
        ILOT      0.000     0.000     0.000         7
          KN      0.000     0.000     0.000         3
        PISN      0.000     0.000     0.000         3
      SLSN-I      1.000     0.071     0.133        14
   SNIa-91bg      0.000     0.000     0.000       263
       SN_Ia      0.883     0.841     0.862      4346
      SN_Iax      0.938     0.696     0.799       263
         TDE      0.000     0.000     0.000         8

    accuracy                          0.889     12869
   macro avg      0.507     0.349     0.379     12869
weighted avg      0.870     0.889     0.877     12869
```

## Confusion matrix

![Confusion matrix](confusion_matrix.png)
