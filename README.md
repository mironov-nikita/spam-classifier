# spam-classifier

A small neural network that says if an SMS is spam. PyTorch + TF-IDF from scikit-learn.

```text
exit: 9
train and validation: 1
test my text: 2
2
input text you want to check:
Congratulations! You won a free ticket, call now to claim your prize
99 %
...
input text you want to check:
Hey, are we still meeting for lunch tomorrow?
0 %
```

## Data

[SMS Spam Collection](https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv), 5572 messages, ~13% of them spam. It's downloaded automatically.
Split: 80% train, 10% validation, 10% test (stratified, so every part has the same share of spam).

## Model

- text -> TF-IDF vector (2500 most frequent words, english stop words removed)
- MLP: 2500 -> 128 -> 32 -> 1 with ReLU and dropout
- BCEWithLogitsLoss, Adam
- weights are saved only when validation loss gets better

## Usage

```
pip install -r requirements.txt
python main.py
```

`1` trains for 3 epochs (and continues from saved weights if they exist), `2` checks your own text.
