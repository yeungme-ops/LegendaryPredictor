# LegendaryPredictor

# Predicting Legendary Pokémon from Battle Stats

Can a machine learning model tell if a Pokémon is Legendary using only its six core battle stats (`HP`, `Attack`, `Defense`, `Sp. Atk`, `Sp. Def`, `Speed`)?

## Data

The classic 800-Pokémon Kaggle dataset, [Pokemon with Stats](https://www.kaggle.com/datasets/abcsds/pokemon) (`Pokemon.csv`). Only about 8.1% of the Pokémon are Legendary, so the classes are heavily imbalanced.

## Approach

- Stratified 80/20 train-test split, so both sets keep the same share of Legendary Pokémon
- Stats standardized using the training data only, so every stat is on the same scale
- Three approaches compared using accuracy and log loss:
  1. Baseline: always guess "not Legendary"
  2. Logistic Regression
  3. Small neural network (`MLPClassifier`, one hidden layer of 8 neurons)

## Results (test set)

| Model | Accuracy | Log loss |
|---|---|---|
| Baseline | ~91.9% | ~0.282 |
| Logistic Regression | ~94.4% | ~0.106 |
| Neural Network | ~95.0% | ~0.093 |

Both models clearly beat the baseline. Some Legendary Pokémon are still missed, because their stats overlap with strong non-Legendary Pokémon (see the confusion tables in the notebook).

## Overfitting

A larger neural network (two hidden layers of 64 neurons) is trained one epoch at a time. The plot of training loss vs test loss shows that training loss keeps dropping as the network fits the training data, while test loss levels off or begins to rise. Bigger or longer training is not always better on new data.

## How to run

1. Open `PK-LG_PJ.ipynb` in Jupyter or Google Colab.
2. Install the requirements:
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn kagglehub
   ```
3. Run the cells in order. The notebook loads `Pokemon.csv` with `kagglehub`.
