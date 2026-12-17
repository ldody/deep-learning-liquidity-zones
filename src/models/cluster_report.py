"""Offline cross-asset comparisons derived solely from the snapshot diagnostics."""
from html import escape

import numpy as np
import pandas as pd

METRICS = ["quality", "coverage", "zones", "noise", "both_sides", "mixed_rate", "silhouette", "ari"]


def report_metrics(panel):
    return METRICS + [key for key in (
        "span", "background", "future_elc", "future_volume", "future_available",
        "overlap_pairs", "raw_zones", "raw_coverage", "statistical", "level_elc", "top10_elc", "top10_count", "raw_overlap")
        if key in panel] + [k for k in panel if (k.startswith("level_") and k != "level_elc") or k.startswith("sensitivity_") or
                           (k.startswith("future_") and k.endswith("m"))]


def asset_summary(panel):
    metrics = report_metrics(panel)
    assets = panel.groupby(["asset", "setting"])[metrics].mean().reset_index()
    assets["rank"] = assets.groupby("asset").quality.rank(ascending=False, method="min")
    ref = assets.loc[assets.setting == "legacy"].set_index("asset").quality
    if ref.empty:
        raise ValueError("The comparison requires the legacy reference in every snapshot")
    assets["gain"] = assets.quality - assets.asset.map(ref)
    grouped = assets.groupby("setting")
    summary = grouped[metrics + ["gain"]].mean()
    summary["median_quality"] = grouped.quality.median()
    summary["asset_sd"] = grouped.quality.std()
    summary["mean_rank"] = grouped["rank"].mean()
    summary["assets"] = grouped.size()
    summary["top_or_tied"] = grouped["rank"].apply(lambda x: (x == 1).sum())
    summary["beats_legacy"] = grouped.gain.apply(lambda x: (x > 1e-12).sum())
    summary = summary.reset_index().sort_values(["quality", "setting"], ascending=[False, True])
    summary["family"] = summary.setting.str.split("_").str[0]
    return assets.sort_values(["asset", "rank"]), summary


def matched(panel, tests):
    metrics = report_metrics(panel)
    # Compare strategies on shared asset-days.
    keys = ["asset", "day"]
    paired = tests.pivot(index=keys, columns="strategy", values="quality").dropna()
    baseline = panel.loc[panel.setting == "legacy"].set_index(keys)
    paired["legacy"] = baseline.quality
    paired = paired.dropna()
    if paired.empty:
        raise ValueError("No matched asset-days for strategy comparison")
    detail = tests.merge(paired.reset_index()[keys], on=keys, validate="many_to_one")
    legacy = baseline.loc[paired.index].reset_index().assign(strategy="legacy")
    detail = pd.concat([detail, legacy], ignore_index=True)
    detail["gain"] = detail.quality - paired.legacy.reindex(
        pd.MultiIndex.from_frame(detail[keys])).to_numpy()
    daily = detail.groupby(["strategy", "day"])[metrics + ["gain"]].mean().reset_index()
    summary = daily.groupby("strategy")[metrics + ["gain"]].mean()
    summary["sessions"] = daily.groupby("strategy").size()
    summary["asset_days"] = len(paired)
    summary["days_ahead"] = daily.groupby("strategy").gain.apply(lambda x: (x > 1e-12).sum())
    summary["worst_day_gain"] = daily.groupby("strategy").gain.min()
    summary["day_sd"] = daily.groupby("strategy").quality.std()
    return detail, daily, summary.reset_index().sort_values("quality", ascending=False)


def table(frame):
    return frame.to_html(index=False, border=0, na_rep="—", float_format=lambda n: f"{n:.4f}")


def bars(frame, key):
    return "".join(
        f'<div class="row"><span>{escape(str(label))}</span><div class="track">'
        f'<div style="width:{min(100, max(0, score*100)):.3f}%"></div></div>'
        f'<b>{score:.4f}</b></div>' for label, score in zip(frame[key], frame.quality))


def write_report(out, panel, audit, selections=None, tests=None, expected=None, *, interim=False):
    metrics = report_metrics(panel)
    assets, overall = asset_summary(panel)
    leaders = overall.drop_duplicates("family")[["family", "setting", "quality", "gain", "mean_rank"]]
    files = {"input_audit": audit, "global_settings": overall, "settings_by_asset": assets,
             "family_leaders": leaders, "settings_by_day": panel.groupby(
                 ["day", "setting"])[metrics].mean().reset_index()}
    n = panel.asset.nunique()
    sessions = panel.day.nunique()
    checked = f"{len(audit)} of {expected} files" if expected else f"{len(audit)} files · completeness unverified"
    notes = [f"{n} assets · {sessions} sessions · {len(overall)} settings · {checked}",
             f"{panel.day.min():%Y-%m-%d} to {panel.day.max():%Y-%m-%d} · "
             f"{audit.minutes.sum():,} usable asset-minutes"]
    if n < 2:
        notes.append("Single asset sample. Cross-asset dispersion is unavailable.")
    if audit.skipped.isna().any():
        notes.append("Some skip logs are missing. Check worker completion.")
    if panel[["day", "asset"]].drop_duplicates().shape[0] < sessions*n:
        notes.append("Some asset-days are absent. See the input audit and daily.csv.")
    if panel.minutes.median() < 30:
        notes.append("Sparse sample. Treat these results as a pipeline check.")
    elif sessions < 13:
        notes.append("Short sample. Interpret rankings as descriptive.")
    page = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Liquidity zones | Cross-asset comparison</title>
<style>
body{margin:3% auto;padding:0 3%;max-width:1160px;font:16px/1.55 system-ui;color:#173248}
h1,h2{letter-spacing:-.035em;line-height:1.2}h2{margin-top:2em}
p{max-width:88ch}header{border-left:5px solid #007a70;padding:1em;background:#edf6f4}
section{overflow:auto;max-height:540px;margin:1em 0}
table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;width:100%}
th,td{text-align:right;white-space:nowrap;border-bottom:1px solid #d9e4ec;padding:7px}
th{position:sticky;top:0;background:#173248;color:white}td:first-child{text-align:left}
tr:nth-child(even){background:#f2f6fa}.row{display:grid;grid-template-columns:minmax(10em,16em) 1fr 4em;gap:10px;align-items:center;font-size:14px}
.track{background:#edf2f7}.track div{height:12px;background:#007a70}
@media print{section{overflow:visible;max-height:none}body{font-size:11px}table{font-size:9px}}
</style><body><h1>Liquidity zones across assets</h1>''',
            "<header>" + "<br>".join(map(escape, notes)) + "</header>",
            ("<p>Quality (ELC) equals enclosed volume share (coverage) minus tick share (span), "
             "averaged across sides. Zones and both_sides describe retained intervals. Noise refers "
             "to raw labels. Background is excluded volume. Future ELC measures five-minute persistence "
             "on available observations only and never enters selection. Gain compares ELC with legacy "
             "HDBSCAN under identical filters. Statistical is the previous selection score.</p>"
             if "span" in panel else
            "<p>Quality is filtered volume coverage times positive within-side silhouette. "
            "A minute scores zero if either side lacks a score or a zone mixes sides. "
            "Gain is the absolute quality difference from the original HDBSCAN. "
            "These diagnostics measure partition quality. They cannot establish execution performance.</p>")]
    if tests is not None:
        detail, daily, comparison = matched(panel, tests)
        common = detail.loc[detail.strategy == "legacy", ["asset", "day", "quality"]]
        fixed = panel.merge(common.rename(columns={"quality": "baseline"}),
                            on=["asset", "day"], validate="many_to_one")
        fixed["gain"] = fixed.quality - fixed.baseline
        fixed_days = fixed.groupby(["setting", "day"])[metrics + ["gain"]].mean().reset_index()
        fixed_summary = fixed_days.groupby("setting")[metrics + ["gain"]].mean()
        fixed_summary["days_ahead"] = fixed_days.groupby("setting").gain.apply(
            lambda x: (x > 1e-12).sum())
        fixed_summary = fixed_summary.reset_index().sort_values("quality", ascending=False)
        files.update(fixed_settings_test=fixed_summary, fixed_settings_days=fixed_days)
        if "level_elc" in panel:
            curve = pd.concat([
                summary[[name, "coverage", "span"]].assign(
                    comparison=name, penalty=penalty,
                    score=summary.coverage-penalty*summary.span).rename(columns={name:"method"})
                for name, summary in [("strategy", comparison), ("setting", fixed_summary)]
                for penalty in (.5, 1., 1.5, 2., 3.)], ignore_index=True)
            baseline = comparison.iloc[0]
            level_curve = pd.DataFrame([dict(method="price_levels", comparison="benchmark",
                coverage=baseline.level_coverage, span=baseline.level_span, penalty=penalty,
                score=baseline.level_coverage-penalty*baseline.level_span)
                for penalty in (.5, 1., 1.5, 2., 3.)])
            files["penalty_curve"] = pd.concat([curve, level_curve], ignore_index=True)
            persistence = comparison[["strategy","future_elc_1m","future_elc","future_elc_15m",
                "future_available_1m","future_available","future_available_15m"]].copy()
            persistence.loc[len(persistence)] = ["price_levels", baseline.level_future_elc_1m,
                baseline.level_future_elc, baseline.level_future_elc_15m, baseline.future_available_1m,
                baseline.future_available, baseline.future_available_15m]
            files["persistence"] = persistence
            page += ["<h2>Persistence at 1, 5 and 15 minutes</h2>",
                     "<p>Unsuffixed future columns represent five minutes.</p>",
                     "<section>"+table(persistence)+"</section>"]
            cols = ["strategy", "quality", "level_elc", "top10_elc"] + [
                k for k in comparison if k.startswith("sensitivity_")]
            files["sensitivity"] = comparison[cols]
            page += ["<h2>Robustness on matched test dates</h2>",
                     "<p>Keep the historical winner fixed. Compare uncapped ELC with isolated "
                     "price levels, the ten largest zones and one filter change at a time. "
                     "Share005 means 0.5% and share02 means 2%.</p>",
                     "<section>" + table(comparison[cols]) + "</section>",
                     "<p>Volume share minus penalty times tick share for unchanged intervals. "
                     "The penalty is one for primary selection.</p>",
                     "<section>" + table(curve[curve.comparison=="strategy"].pivot(
                         index="method", columns="penalty", values="score").reset_index()) + "</section>"]
        counts = selections.groupby(["strategy", "setting"]).size().reset_index(name="folds")
        counts["share"] = counts.folds / counts.groupby("strategy").folds.transform("sum")
        files.update(matched_strategies=comparison, matched_days=daily, selection_frequency=counts,
                     strategies_by_asset=detail.groupby(["asset", "strategy"])[metrics + ["gain"]].mean().reset_index(),
                     fold_scores=tests.groupby(["strategy", "fold", "setting", "day"])[metrics].mean()
                     .groupby(level=[0, 1, 2]).mean().reset_index())
        page += ["<h2>Held-out results on matched dates</h2>",
                 "<p>All strategies and the original HDBSCAN use the same asset-days. "
                 "Assets receive equal weight within each day, then days receive equal weight. "
                 "Days ahead counts strictly positive daily gains. "
                 "Ties do not count as wins.</p>", bars(comparison, "strategy"),
                 "<section>" + table(comparison) + "</section>",
                 "<h2>How often each setting was selected</h2><section>" + table(counts) + "</section>",
                 "<details><summary>Daily held-out gains versus original HDBSCAN</summary><section>" +
                 table(daily.pivot(index="day", columns="strategy", values="gain").reset_index()) +
                 "</section></details>",
                 "<h2>Fixed configurations on the same test dates</h2>",
                 "<p>Every setting is held constant across the matched test dates. "
                 "This is an exploratory comparison. Selecting a winner from this table would reuse test data.</p>",
                 "<section>" + table(fixed_summary) + "</section>"]
    else:
        page.append("<h2>Descriptive comparison only</h2><p>No held-out evaluation was requested.</p>")
    if interim:
        page.insert(1, "<header><strong>INTERIM · Partial coverage</strong><br>"
                    "Workers reach different dates at different speeds. Early rankings may favor faster assets. "
                    "See the input audit below for coverage. Do not select parameters from this report.</header>")
    page += ["<h2>All settings over available observations</h2>" if interim else
             "<h2>All settings over the full sample</h2>",
             ("<p>Only saved observations through the specified cutoff are included. " if interim else
              "<p>These rankings include test dates. Use them for description only. ") +
             "Minutes are averaged within each asset-day, then days within each asset, then assets equally. "
             "Top counts include ties. Asset SD measures dispersion across asset means.</p>",
             bars(overall, "setting"), "<section>" + table(overall) + "</section>",
             "<p>Coverage, noise and both_sides are fractions. Silhouette averages available two-sided scores only. "
             "ARI measures agreement with the original grouping. Mixed rate is the fraction of minutes with mixed sides.</p>",
             "<h2>Leading observed setting per family</h2><section>" + table(leaders) + "</section>",
             "<h2>Quality by asset</h2><section>" +
             table(assets.pivot(index="asset", columns="setting", values="quality")[overall.setting].reset_index()) +
             "</section><h2>Input audit</h2><section>" + table(audit) + "</section>",
             "<p>Skipped counts come from the workers. Minutes absent from the input book do not appear in skip logs.</p>",
             "</body></html>"]
    for name, data in files.items():
        data.to_csv(out / f"{name}.csv", index=False)
    (out / "report.html").write_text("\n".join(page), encoding="utf-8")
