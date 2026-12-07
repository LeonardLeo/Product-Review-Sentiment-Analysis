"""Build a self-contained, aggregate-only sentiment evaluation report."""
import argparse
import json
from pathlib import Path

def report_data(metrics):
    chosen = metrics["selected"]
    result = metrics["results"][chosen]
    triage = result["complaint_triage"]
    sweep = {round(row["threshold"], 6): row for row in triage["threshold_sweep"]}
    for name in ("default", "training_selected"):
        row = triage[name]["point"]
        sweep[round(row["threshold"], 6)] = row
    rows = sorted(sweep.values(), key=lambda r:r["threshold"])
    total = metrics["test_rows"]
    for row in rows:
        if sum(row[k] for k in ("true_positive","false_positive","true_negative","false_negative")) != total:
            raise ValueError("Threshold counts do not reconcile to held-out sample")
    return {"selected": chosen, "test_rows": total, "train_rows": metrics["train_rows"],
            "source_rows": metrics["data"]["source_rows"], "eligible_rows": metrics["data"]["eligible_rows"],
            "customers": metrics["test_customers"], "source_product_parents": metrics["data"]["source_product_parents"],
            "models": [{"name": name, "macro_f1": r["macro_f1"], "accuracy": r["accuracy"],
                        "cv_f1": metrics["training_cv"][name]["mean_macro_f1"]}
                       for name,r in metrics["results"].items()],
            "sweep": rows, "default": triage["default"], "tuned": triage["training_selected"],
            "cohorts": triage["review_length"]}

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Product reviews | Sentiment evaluation</title>
<style>
:root{--paper:#f8f6f1;--ink:#202d3e;--muted:#566477;--line:#d8dce1;--blue:#365776;--copper:#a55d32;--white:#fff}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:28px 24px 48px}header{border-top:5px solid var(--ink);padding:22px 0 16px}h1,h2{font-family:Georgia,serif;font-weight:normal;line-height:1.15}h1{font-size:clamp(2rem,5vw,3.5rem);margin:8px 0}h2{font-size:1.8rem;margin:0 0 12px}h3{font-size:1rem;margin:0 0 12px}.eyebrow{font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;font-weight:700;color:var(--muted)}p{margin:8px 0 16px}.muted,small{color:var(--muted)}.tabs{display:flex;gap:8px;flex-wrap:wrap;border-bottom:1px solid var(--line);margin:12px 0 24px;padding-bottom:12px}button{font:inherit;cursor:pointer;border:1px solid var(--line);background:var(--white);color:var(--ink);padding:8px 14px;border-radius:4px}button[aria-pressed=true],button[aria-selected=true]{background:var(--ink);color:white;border-color:var(--ink)}button:focus-visible,input:focus-visible{outline:3px solid var(--copper);outline-offset:3px}.panel[hidden]{display:none}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.stat{background:var(--white);border-top:3px solid var(--blue);padding:14px;min-width:0}.stat strong{display:block;font:2rem Georgia,serif;font-variant-numeric:tabular-nums}.stat span{font-size:.83rem;color:var(--muted)}.split{display:grid;grid-template-columns:1.3fr 1fr;gap:20px;margin:20px 0}.surface{background:var(--white);border:1px solid var(--line);padding:20px;min-width:0}.bar{height:10px;background:#e7eaee;margin:6px 0 15px}.bar i{display:block;background:var(--blue);height:100%}.bar.copper i{background:var(--copper)}.line{display:flex;justify-content:space-between;gap:12px;align-items:baseline}.line strong{font-variant-numeric:tabular-nums}.range{width:100%;accent-color:var(--blue);margin:15px 0}.controls{display:flex;gap:8px;flex-wrap:wrap}.note{border-left:3px solid var(--copper);padding:4px 14px;color:var(--muted);margin:20px 0}.table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:.9rem}th,td{text-align:left;padding:10px 8px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}th{font-size:.75rem;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}footer{border-top:1px solid var(--line);padding-top:20px;margin-top:30px;font-size:.85rem;color:var(--muted)}.matrix{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.matrix div{padding:12px;background:#edf1f5}.matrix .error{background:#f3e7dc}.matrix strong{display:block;font-size:1.5rem}.matrix span{font-size:.82rem} @media(max-width:720px){main{padding:16px}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.split{grid-template-columns:1fr}.surface{padding:14px}.stat strong{font-size:1.65rem}}@media print{.panel[hidden]{display:block}.tabs,.controls,.range{display:none}.surface{break-inside:avoid}body{background:white}}
</style></head><body><main>
<header><div class="eyebrow">Text classification / Evaluation study</div><h1>Product review sentiment</h1><p>Finding negative reviews without overwhelming a customer service team.</p><small>Customer-disjoint evaluation · Rating-derived labels · One product family</small></header>
<nav class="tabs" aria-label="Report sections"><button data-tab="overview" aria-pressed="true">Overview</button><button data-tab="triage" aria-pressed="false">Complaint triage</button><button data-tab="cohorts" aria-pressed="false">Review length</button><button data-tab="method" aria-pressed="false">Method and limits</button></nav>
<section id="overview" class="panel"><h2>Model performance</h2><div class="grid" id="overview-stats"></div><div class="split"><article class="surface"><h3>Held-out macro F1</h3><div id="models"></div></article><article class="surface"><h3>What the comparison tells us</h3><p>A majority classifier can achieve high accuracy by ignoring negative reviews. Macro F1 gives both classes equal weight.</p><p>The selected model uses word and character TF-IDF features and balanced logistic regression when that configuration leads training cross-validation. Model selection uses training folds only.</p></article></div></section>
<section id="triage" class="panel" hidden><h2>Complaint triage</h2><p>Explore observed outcomes at different score thresholds. Higher thresholds flag fewer reviews but may miss more complaints.</p><div class="surface"><div class="line"><label for="threshold">Negative class score threshold</label><strong id="threshold-value"></strong></div><input id="threshold" class="range" type="range" min="0" step="1"><div class="controls"><button id="default">Default (0.5)</button><button id="tuned">Training-selected</button></div><div class="grid" id="triage-stats" style="margin-top:20px" aria-live="polite"></div></div><div class="split"><article class="surface"><h3>Detection and workload</h3><div id="bars"></div></article><article class="surface"><h3>Classification outcomes</h3><div class="matrix" id="matrix"></div></article></div><article class="surface"><h3>95% customer-bootstrap intervals</h3><div class="table-wrap"><table><thead><tr><th>Metric</th><th>Default</th><th>Training-selected</th></tr></thead><tbody id="intervals"></tbody></table></div></article><p class="note">The sweep is a retrospective diagnostic, not a deployment recommendation. Scores are not calibrated probabilities. Intervals condition on the fitted model and held-out sample.</p></section>
<section id="cohorts" class="panel" hidden><h2>Does review length matter?</h2><p>Performance at the training-selected threshold. Each row includes at least 30 reviews.</p><article class="surface"><div class="table-wrap"><table><thead><tr><th>Review length</th><th>Reviews</th><th>Negative reviews</th><th>Precision</th><th>Recall</th><th>Missed</th></tr></thead><tbody id="lengths"></tbody></table></div><div id="length-bars" style="margin-top:22px"></div></article><p class="note">Differences are descriptive. Class prevalence and review content also vary by length, so this does not establish a causal effect of length.</p></section>
<section id="method" class="panel" hidden><h2>Data and evaluation</h2><div class="grid" id="data-stats"></div><div class="split"><article class="surface"><h3>Evaluation design</h3><p>One- and two-star reviews form the negative class; four- and five-star reviews form the positive class. Three-star reviews are excluded. Normalised duplicate and conflicting-label texts are removed. The train/test split holds out entire customers.</p><p>TF-IDF fits within each training fold. Threshold selection uses training out-of-fold predictions; held-out results are descriptive.</p></article><article class="surface"><h3>Scope</h3><p>Star ratings are a proxy for sentiment rather than independent human annotations. The supplied data covers one product family; these results do not establish performance on unseen product families or future reviews.</p><p>No review text, customer identifiers or model vocabulary is included in this report.</p></article></div></section>
<footer>Aggregate evaluation report · Generated from the Python analysis output · Works offline</footer></main>
<script id="metrics" type="application/json">__METRICS__</script>
<script>
"use strict";
const d=JSON.parse(document.getElementById("metrics").textContent);
const el=id=>document.getElementById(id), num=v=>v.toLocaleString("en-GB"), pct=v=>v===null?"—":(100*v).toFixed(1)+"%";
const names={majority:"Majority baseline",naive_bayes:"Naive Bayes",balanced_logistic:"Balanced word logistic",word_character_logistic:"Word + character logistic"};
function node(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;}
function stats(id,values){const root=el(id);root.replaceChildren();for(const [label,value] of values){const n=node("div",undefined,"stat");n.append(node("span",label),node("strong",value));root.append(n);}}
function bar(root,label,value,copper=false,formatted=pct(value)){const line=node("div",undefined,"line");line.append(node("span",label),node("strong",formatted));const track=node("div",undefined,copper?"bar copper":"bar");const fill=node("i");fill.style.width=(100*Math.max(0,Math.min(1,value??0)))+"%";track.append(fill);root.append(line,track);}
function row(root,values){const tr=node("tr");values.forEach(v=>tr.append(node("td",v)));root.append(tr);}
const chosen=d.models.find(m=>m.name===d.selected);
stats("overview-stats",[["Held-out reviews",num(d.test_rows)],["Macro F1",chosen.macro_f1.toFixed(3)],["Accuracy",pct(chosen.accuracy)],["Training CV F1",chosen.cv_f1.toFixed(3)]]);
d.models.forEach(m=>bar(el("models"),names[m.name]??m.name,m.macro_f1,m.name===d.selected,m.macro_f1.toFixed(3)));
stats("data-stats",[["Source rows",num(d.source_rows)],["Eligible rows",num(d.eligible_rows)],["Training reviews",num(d.train_rows)],["Held-out customers",num(d.customers)]]);
for(const c of d.cohorts){row(el("lengths"),[c.cohort,num(c.reviews),num(c.true_positive+c.false_negative),pct(c.precision),pct(c.recall),num(c.false_negative)]);bar(el("length-bars"),c.cohort+" · negative recall",c.recall);}
function interval(v){return v?pct(v.lower)+" – "+pct(v.upper):"—";}
for(const [key,label] of [["precision","Precision"],["recall","Recall"],["workload_fraction","Workload"]])row(el("intervals"),[label,interval(d.default.intervals[key]),interval(d.tuned.intervals[key])]);
const slider=el("threshold");slider.max=d.sweep.length-1;
function render(i){const r=d.sweep[i];slider.value=i;el("threshold-value").textContent=r.threshold.toFixed(3);slider.setAttribute("aria-valuetext",r.threshold.toFixed(3));stats("triage-stats",[["Flagged",num(r.flagged)],["Detected",num(r.true_positive)],["False alerts",num(r.false_positive)],["Missed",num(r.false_negative)]]);el("bars").replaceChildren();bar(el("bars"),"Precision",r.precision,true);bar(el("bars"),"Recall",r.recall);bar(el("bars"),"Share flagged",r.workload_fraction);const root=el("matrix");root.replaceChildren();for(const [label,key,error] of [["Negative detected","true_positive",false],["Negative missed","false_negative",true],["Positive flagged","false_positive",true],["Positive retained","true_negative",false]]){const n=node("div",undefined,error?"error":"");n.append(node("span",label),node("strong",num(r[key])));root.append(n);}}
function selectThreshold(t){render(d.sweep.findIndex(r=>Math.abs(r.threshold-t)<1e-8));}
slider.addEventListener("input",()=>render(Number(slider.value)));el("default").addEventListener("click",()=>selectThreshold(d.default.point.threshold));el("tuned").addEventListener("click",()=>selectThreshold(d.tuned.point.threshold));selectThreshold(d.tuned.point.threshold);
for(const b of document.querySelectorAll("[data-tab]"))b.addEventListener("click",()=>{for(const btn of document.querySelectorAll("[data-tab]"))btn.setAttribute("aria-pressed",String(btn===b));for(const p of document.querySelectorAll(".panel"))p.hidden=p.id!==b.dataset.tab;});
</script></body></html>"""

def render(metrics):
    payload = json.dumps(report_data(metrics), ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return TEMPLATE.replace("__METRICS__", payload)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics",type=Path,default=Path("results/metrics.json"))
    parser.add_argument("--output",type=Path,default=Path("results/report.html"))
    args=parser.parse_args()
    html=render(json.loads(args.metrics.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(html,encoding="utf-8")
if __name__=="__main__":
    main()
