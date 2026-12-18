"""Adjusted concentration at frozen intervals. Input means are fractions."""
import numpy as np
import pandas as pd


def persistence(frame, overlap, matched):
    scale=1-frame[overlap]
    prefix="common_" if matched else ""
    result=pd.DataFrame(index=frame.index)
    if matched:
        result["available"]=frame.common_available
    result["overlap"]=frame[overlap]
    initial=frame[prefix+"quality"]*scale
    result["eval_0"]=initial
    for h, suffix in [(1,"_1m"),(5,""),(15,"_15m")]:
        col=f"common_elc_{h}m" if matched else "future_elc"+suffix
        later=frame[col]*scale
        result[f"eval_{h}m"]=later
        result[f"delta_{h}m_pp"]=100*(later-initial)
        result[f"change_{h}m_pct"]=100*(later-initial)/initial.where(initial>1e-12)
    return result


def export(frame,out,name,matched):
    frame.to_csv(out/(name+".csv"),index=True)
    caveat=("Only minutes observable at all three horizons enter this table." if matched else
            "Provisional comparison. Each horizon uses available observations. The original archive lacks matched minute baselines.")
    lines=["# Adjusted persistence","",caveat,"",
           "Eval in percentage points. Each change is relative to detection. A dash indicates an undefined value.","",
           "| Setting | Eval 0 | Eval +1 | Change | Eval +5 | Change | Eval +15 | Change |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for index,row in frame.iterrows():
        label=" / ".join(index) if isinstance(index,tuple) else index
        values=[row.eval_0]
        for h in (1,5,15):
            values.extend([row[f"eval_{h}m"],row[f"change_{h}m_pct"]])
        cells=["-" if not np.isfinite(v) else f"{v:+.1f}%" if i in (2,4,6) else f"{100*v:.2f}"
               for i,v in enumerate(values)]
        lines.append("| "+label+" | "+" | ".join(cells)+" |")
    (out/(name+".md")).write_text("\n".join(lines)+"\n",encoding="utf8")
