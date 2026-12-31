import sys, joblib, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv(sys.argv[1]).dropna(subset=["text", "rating"]).drop_duplicates("text")
df["label"] = df.rating.map(lambda r: "Negative" if r <= 2 else "Neutral" if r == 3 else "Positive")
print(df.label.value_counts(), "\nMedian words:", df.text.str.split().str.len().median())
Xtr, Xte, ytr, yte = train_test_split(df.text, df.label, test_size=0.2, stratify=df.label, random_state=42)

models = {"Majority": DummyClassifier(), "NaiveBayes": MultinomialNB(),
          "LogReg": LogisticRegression(max_iter=1000, class_weight="balanced"),
          "LinearSVM": LinearSVC(class_weight="balanced")}
best, best_score = None, -1
for name, clf in models.items():
    pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", clf)])
    score = cross_val_score(pipe, Xtr, ytr, cv=3, scoring="f1_macro").mean()
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    print(f"\n== {name} (CV macro-F1 {score:.2f}) ==")
    print(classification_report(yte, pred, zero_division=0))
    print(confusion_matrix(yte, pred))
    if name != "Majority" and score > best_score:
        best, best_score = pipe, score
joblib.dump(best, "model.joblib")

vec = TfidfVectorizer(ngram_range=(1, 2))
M = vec.fit_transform(Xtr)
words = vec.get_feature_names_out()
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, label in zip(axes, ["Negative", "Neutral", "Positive"]):
    s = pd.Series(M[(ytr == label).values].mean(axis=0).A1, index=words).nlargest(10)
    ax.barh(s.index[::-1], s.values[::-1])
    ax.set_title(label)
plt.tight_layout()
plt.savefig("top_words.png")
