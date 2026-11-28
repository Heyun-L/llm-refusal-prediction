# Competition data

The original files are intentionally not redistributed in this repository.
The task and data were provided for the Université de Montréal IFT3395 course.

If you have authorized access, obtain the files from the Kaggle competition:
https://www.kaggle.com/competitions/the-llm-safety-mandate/data

Access may require a Kaggle account and permission from the organizer.
Place the original files here, without renaming columns:

```text
data/
    train.csv
    test.csv
    sample_submission.csv
```

`train.csv` has 1800 rows with these columns:

```text
id,modal_conditionnel,mise_a_distance,imperatif_debut,n_obligations,part_majuscules,v1,v2,v3,v4,refus
```

`test.csv` has 1198 rows with the same columns except `refus`.
`sample_submission.csv` has the columns `id` and `refus` in test-row order.
The notebooks check missing values, feature columns and test-row ordering before modeling.

Without access to the competition files, the executed notebooks can still be read,
and the classifier tests can be run using their small synthetic examples.
Those test examples are not used to report competition performance.
