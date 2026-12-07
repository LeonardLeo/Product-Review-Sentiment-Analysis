"""Estimate rating-derived sentiment using review text and customer-disjoint evaluation."""
from pathlib import Path
import hashlib,json,re
from triage import triage, bootstrap_triage, length_breakdown
from html import unescape
from sklearn.pipeline import FeatureUnion
from sklearn.metrics import precision_recall_curve, balanced_accuracy_score
import numpy as np,pandas as pd
from sklearn.model_selection import GroupShuffleSplit,GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix,f1_score,accuracy_score,average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/"Amazon Product Review.txt"
LABELS=["negative","positive"]

def normalise(value):
    text=unescape(str(value)).casefold()
    text=re.sub(r"<br\s*/?>", " ", text)
    text=re.sub(r"</?(?:p|div|span|b|i|strong|em)\b[^>]*>", " ", text)
    text=re.sub(r"https?://\S+|www\.\S+"," URL ",text)
    text=re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b"," EMAIL ",text)
    return " ".join(text.split())

def prepare(raw):
    rating=pd.to_numeric(raw.star_rating,errors="coerce")
    valid=rating.isin([1,2,3,4,5])
    neutral=rating.eq(3)
    body=raw.review_body.fillna("").map(normalise)
    group=raw.customer_id.astype("string").str.strip()
    good=valid&~neutral&body.ne("")&group.notna()&group.ne("")
    f=pd.DataFrame({"text":body[good],"group":group[good],"label":np.where(rating[good]>=4,"positive","negative")})
    conflicts=f.groupby("text").label.transform("nunique").gt(1)
    clean=f.loc[~conflicts].copy()
    duplicate=clean.duplicated("text")
    clean=clean.loc[~duplicate].reset_index(drop=True)
    report={"source_rows":len(raw),"invalid_rating":int((~valid).sum()),"neutral_rating":int(neutral.sum()),"blank_review":int(body.eq("").sum()),"missing_customer_group":int((group.isna()|group.eq("")).sum()),"excluded_before_dedup":int((~good).sum()),"conflicting_text_rows":int(conflicts.sum()),"duplicate_text_rows":int(duplicate.sum()),"eligible_rows":len(clean),"customer_groups":int(clean.group.nunique()),"class_counts":{str(k):int(v) for k,v in clean.label.value_counts().items()}}
    return clean,report

def models():
    def vec():return TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=60000,sublinear_tf=True,strip_accents="unicode")
    def char():return TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=3,max_features=45000,sublinear_tf=True)
    return {"majority":make_pipeline(TfidfVectorizer(min_df=1,max_features=100),DummyClassifier(strategy="most_frequent")),
            "naive_bayes":make_pipeline(vec(),MultinomialNB(alpha=.5)),
            "balanced_logistic":make_pipeline(vec(),LogisticRegression(max_iter=1500,class_weight="balanced",random_state=42)),
            "word_character_logistic":make_pipeline(FeatureUnion([("words",vec()),("characters",char())]),LogisticRegression(max_iter=1500,class_weight="balanced",random_state=42))}

def indices(f):
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(f.text,f.label,groups=f.group))
    assert not set(f.group.iloc[tr])&set(f.group.iloc[te])
    assert not set(f.text.iloc[tr])&set(f.text.iloc[te])
    if f.label.iloc[tr].nunique()!=2 or f.label.iloc[te].nunique()!=2:raise ValueError("Both classes are required in each partition")
    return tr,te

def run():
    raw=pd.read_csv(SOURCE,usecols=["star_rating","review_body","customer_id","product_parent","product_id"],dtype={"product_parent":"string","product_id":"string","customer_id":"string"},low_memory=False)
    f,q=prepare(raw);q["source_product_parents"]=int(raw.product_parent.nunique());q["source_product_ids"]=int(raw.product_id.nunique());tr,te=indices(f);training=f.iloc[tr];test=f.iloc[te]
    folds=list(GroupKFold(n_splits=3).split(training.text,training.label,groups=training.group))
    scores={}
    for name in models():
        vals=[]
        oof=np.full(len(training),np.nan)
        for a,b in folds:
            assert not set(training.group.iloc[a])&set(training.group.iloc[b])
            if training.label.iloc[a].nunique()!=2:raise ValueError("A training fold lacks a class")
            m=models()[name];m.fit(training.text.iloc[a],training.label.iloc[a])
            oof[b]=m.predict_proba(training.text.iloc[b])[:,list(m.classes_).index("negative")]
            vals.append(float(f1_score(training.label.iloc[b],m.predict(training.text.iloc[b]),labels=LABELS,average="macro",zero_division=0)))
        assert np.isfinite(oof).all()
        thresholds=np.linspace(.10,.90,33)
        truth=training.label.to_numpy()
        candidates=[(float(f1_score(truth,np.where(oof>=t,"negative","positive"),labels=LABELS,average="macro",zero_division=0)),float(t)) for t in thresholds]
        best=max(candidates,key=lambda item:(item[0],-abs(item[1]-.5)))
        scores[name]={"fold_macro_f1":vals,"mean_macro_f1":float(np.mean(vals)),"training_oof_macro_f1":best[0],"training_oof_threshold":best[1]}
    chosen=max(scores,key=lambda k:scores[k]["mean_macro_f1"])
    results={}
    curves={}
    for name,m in models().items():
        m.fit(training.text,training.label);pred=m.predict(test.text)
        p=m.predict_proba(test.text)[:,list(m.classes_).index("negative")]
        precision,recall,_=precision_recall_curve(test.label.eq("negative"),p)
        curves[name]=(recall,precision)
        threshold=scores[name]["training_oof_threshold"]
        tuned=np.where(p>=threshold,"negative","positive")
        results[name]={"balanced_accuracy":float(balanced_accuracy_score(test.label,pred)),"threshold_diagnostic":{"threshold":threshold,"macro_f1":float(f1_score(test.label,tuned,labels=LABELS,average="macro",zero_division=0)),"confusion_matrix":confusion_matrix(test.label,tuned,labels=LABELS).tolist()},"accuracy":float(accuracy_score(test.label,pred)),"macro_f1":float(f1_score(test.label,pred,labels=LABELS,average="macro",zero_division=0)),"negative_average_precision":float(average_precision_score(test.label.eq("negative"),p)),"class_report":classification_report(test.label,pred,labels=LABELS,output_dict=True,zero_division=0),"confusion_matrix":confusion_matrix(test.label,pred,labels=LABELS).tolist()}
        if name == chosen:
            truth = test.label.eq("negative").to_numpy()
            results[name]["complaint_triage"] = {
                "default": bootstrap_triage(truth, p, test.group.to_numpy(), .5),
                "training_selected": bootstrap_triage(truth, p, test.group.to_numpy(), threshold),
                "threshold_sweep": [triage(truth, p, t) for t in np.linspace(0, 1, 21)],
                "review_length": length_breakdown(test.text, truth, p, threshold)}
    report={"data":q,"source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),"train_rows":len(training),"test_rows":len(test),"train_customers":int(training.group.nunique()),"test_customers":int(test.group.nunique()),"customer_overlap":0,"training_cv":scores,"selected":chosen,"results":results}
    out=ROOT/"results";out.mkdir(exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.family":"DejaVu Sans","axes.titleweight":"normal","figure.facecolor":"#ffffff","axes.facecolor":"#ffffff","text.color":"#221e32","axes.labelcolor":"#221e32"})
    fig,ax=plt.subplots(figsize=(9,4.5),constrained_layout=True)
    names=list(results);ax.barh([n.replace("_"," ").title() for n in names],[results[n]["macro_f1"] for n in names],color=["#6543b9" if n==chosen else "#bcb6d0" for n in names])
    ax.set(title="Rating-derived sentiment on held-out customers",xlabel="Held-out macro F1",xlim=(0,1))
    ax.bar_label(ax.containers[0],fmt="%.3f",padding=5,fontsize=10)
    fig.savefig(out/"model_comparison.png",dpi=160);plt.close(fig)
    matrix=np.asarray(results[chosen]["confusion_matrix"])
    fig,ax=plt.subplots(figsize=(6,5),constrained_layout=True)
    rates=matrix / matrix.sum(axis=1,keepdims=True)
    im=ax.imshow(rates,cmap="Purples",vmin=0,vmax=1)
    ax.set_xticks(range(2),LABELS);ax.set_yticks(range(2),LABELS);ax.set(title="Held-out confusion matrix",xlabel="Predicted label",ylabel="Rating-derived label")
    for i in range(2):
        for j in range(2):ax.text(j,i,f"{matrix[i,j]:,}\n{rates[i,j]:.1%}",ha="center",va="center",color="white" if rates[i,j]>.5 else "#221e32")
    fig.colorbar(im,ax=ax,label="Share of actual class");fig.savefig(out/"confusion_matrix.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
    palette=["#887c9e","#89839d","#6543b9","#ae4360"]
    for (name,(recall,precision)),color in zip(curves.items(),palette):
        if name != "majority":
            ax.step(recall,precision,where="post",label=name.replace("_"," ").title(),color=color,linewidth=2)
    ax.axhline(float(test.label.eq("negative").mean()),linestyle="--",color="#777777",label="Negative prevalence")
    ax.set(title="Finding negative reviews",xlabel="Negative review recall",ylabel="Negative review precision",xlim=(0,1),ylim=(0,1.03))
    ax.legend(loc="lower left",fontsize=9,frameon=True,facecolor="#ffffff")
    fig.savefig(out/"negative_precision_recall.png",dpi=160);plt.close(fig)
    diagnostic=results[chosen]["complaint_triage"]
    sweep=diagnostic["threshold_sweep"]
    fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)
    for key,label,color in [("precision","Precision","#ae4360"),("recall","Recall","#6543b9"),("workload_fraction","Share flagged","#777184")]:
        ax.plot([r["threshold"] for r in sweep],[np.nan if r[key] is None else r[key] for r in sweep],label=label,color=color,linewidth=2)
    ax.axvline(diagnostic["training_selected"]["point"]["threshold"],color="#777777",linestyle=":",label="Training-selected threshold")
    ax.set(title="Complaint triage: detection versus workload",xlabel="Negative class score threshold",ylabel="Share",xlim=(0,1),ylim=(0,1.03))
    ax.legend(frameon=False,loc="center left")
    fig.savefig(out/"threshold_tradeoff.png",dpi=160);plt.close(fig)
    cohorts=diagnostic["review_length"]
    fig,ax=plt.subplots(figsize=(9,4.5),constrained_layout=True)
    y=np.arange(len(cohorts))
    ax.barh(y-.18,[r["recall"] if r["recall"] is not None else np.nan for r in cohorts],height=.32,label="Recall",color="#6543b9")
    ax.barh(y+.18,[r["precision"] if r["precision"] is not None else np.nan for r in cohorts],height=.32,label="Precision",color="#ae4360")
    ax.set_yticks(y,[f'{r["cohort"]}  (n={r["reviews"]:,})' for r in cohorts]);ax.invert_yaxis()
    ax.set(title="Complaint detection by review length",xlabel="Share",xlim=(0,1.05))
    ax.legend(frameon=False,loc="lower right")
    fig.savefig(out/"review_length.png",dpi=160);plt.close(fig)
    print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":run()
