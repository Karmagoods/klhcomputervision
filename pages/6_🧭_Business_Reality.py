"""KLH Business Reality — separate restaurant assessment workspace."""
from datetime import date
from html import escape
import re

import streamlit as st

from business_reality import METHODOLOGY_VERSION
from business_reality.db import (
    create_action,
    create_assessment,
    create_business,
    create_finding,
    create_risk,
    get_assessment,
    initialize_database,
    list_assessments,
    list_businesses,
    save_financial_inputs,
    save_response,
    set_assessment_status,
    update_action_status,
    update_risk_status,
)
from business_reality.methodology import (
    CONFIDENCE_LEVELS,
    DIMENSIONS,
    EVIDENCE_TYPES,
    QUESTIONS_BY_DIMENSION,
    RISK_CATEGORIES,
    RISK_SEVERITIES,
    calculate_financial_metrics,
    calculate_scorecard,
)


def _money(value):
    return f"R {value:,.2f}" if value is not None else "Not calculated"


def _percent(value):
    return f"{value:.1f}%" if value is not None else "Not calculated"


def build_report(data, card):
    rows = [
        "# KLH Business Reality Report — DRAFT",
        "",
        f"**Business:** {data['business_name']}",
        f"**Assessment:** {data['title']}",
        f"**Date:** {data['assessment_date']} · **Methodology:** v{data['methodology_version']} · **Status:** {data['status']}",
        f"**Trading period:** {data['period_start'] or 'Not specified'} to {data['period_end'] or 'Not specified'}",
        "",
        "> Operational and commercial consulting assessment only. This is not a statutory audit, accounting or tax opinion, legal opinion, or food-safety or OHS certification.",
        "",
        "## Assessment summary",
    ]
    if card["overall_score"] is None:
        rows.append("No scored questions yet; an overall score is not available.")
    else:
        provisional = " — PROVISIONAL" if card["is_provisional"] else ""
        rows.append(f"**Overall score: {card['overall_score']:.2f} / 5{provisional}**")
    rows.append(f"Assessed dimension weight: {card['assessed_weight']:.0f}% · Weighted question coverage: {card['weighted_question_coverage']:.0f}%")
    rows.extend(["", "## Dimension scorecard", "| Dimension | Weight | Average | Question coverage |", "|---|---:|---:|---:|"])
    for item in card["dimensions"]:
        avg = f"{item['average']:.2f} / 5" if item["average"] is not None else "Not assessed"
        coverage = f"{item['coverage'] * 100:.0f}%" if item["coverage"] is not None else "N/A"
        rows.append(f"| {item['name']} | {item['weight']}% | {avg} | {coverage} |")
    rows.extend(["", "## Critical risk flags"])
    active_risks = [risk for risk in data["risks"] if risk["status"] != "Resolved"]
    if not active_risks:
        rows.append("No unresolved risk flags have been recorded. This does not establish that no risks exist.")
    for risk in active_risks:
        rows.append(f"- **{risk['severity']} · {risk['category']} · {risk['status']}:** {risk['description']} (Evidence: {risk['evidence_type']}; source: {risk['evidence_source'] or 'not recorded'}; next step: {risk['immediate_action'] or 'not recorded'}; owner: {risk['owner'] or 'unassigned'}).")
    fin = data["financial_inputs"]
    metrics = calculate_financial_metrics(fin)
    rows.extend(["", "## Financial indicators", f"Period: {fin.get('period_covered') or 'Not specified'} · Evidence: {fin.get('evidence_type','Not assessed')} · Confidence: {fin.get('confidence','Insufficient')} · Source: {fin.get('evidence_source') or 'Not recorded'}", "", f"- Net sales: {_money(fin.get('net_sales'))}", f"- Cost of sales: {_money(metrics['cost_of_sales'])} ({_percent(metrics['cost_of_sales_pct'])} of net sales)", f"- Gross profit: {_money(metrics['gross_profit'])}", f"- Labour: {_money(fin.get('labour_cost'))} ({_percent(metrics['labour_pct'])} of net sales)", f"- Prime cost: {_money(metrics['prime_cost'])} ({_percent(metrics['prime_cost_pct'])} of net sales)", f"- Recorded waste: {_money(fin.get('waste_value'))} · denominator: {fin.get('waste_denominator_label') or 'Not specified'} · waste rate: {_percent(metrics['waste_pct'])}"])
    if fin.get("limitations"):
        rows.append(f"- Limitations/definitions: {fin['limitations']}")
    rows.extend(["", "## Findings and recommendations"])
    if not data["findings"]:
        rows.append("No findings recorded yet.")
    for finding in data["findings"]:
        rows.extend([
            f"### {finding['priority']}: {finding['title']}",
            f"- Problem: {finding['problem'] or 'Not specified'}",
            f"- Evidence ({finding['evidence_type']}; confidence {finding['confidence']}): {finding['evidence'] or 'Not recorded'}",
            f"- Impact: {finding['impact'] or 'Not quantified'}",
            f"- Root cause to investigate: {finding['root_cause_to_investigate'] or 'Not specified'}",
            f"- Recommendation: {finding['recommendation'] or 'Not specified'}",
            f"- Owner/timeframe/measure: {finding['owner'] or 'Unassigned'} / {finding['timeframe'] or 'Not set'} / {finding['success_measure'] or 'Not set'}",
        ])
    rows.extend(["", "## 30/60/90-day action plan"])
    if not data["actions"]:
        rows.append("No actions recorded yet.")
    for action in data["actions"]:
        rows.append(f"- **{action['phase']} · {action['status']}** {action['action']} — owner: {action['owner'] or 'unassigned'}; deadline: {action['due_date'] or 'not set'}; measure: {action['measure'] or 'not set'}.")
    rows.extend(["", "## Evidence limitations and scope", data["scope_notes"] or "No additional scope notes recorded.", "", "Scores are based only on questions marked scored. Not-evaluated questions are not treated as failures. Estimated and reported information is not presented as independently verified. The score bands are internal descriptive bands, not industry benchmarks or a guarantee of profitability.", ""])
    return "\n".join(rows)


def _inline_html(value):
    escaped = escape(value)
    return re.sub(r'\*\*(.+?)\*\*', lambda match: '<strong>' + match.group(1) + '</strong>', escaped)


def markdown_report_html(data, card, markdown):
    """Render a small safe subset of Markdown into printable standalone HTML."""
    parts = []
    in_list = False
    in_table = False
    for raw in markdown.splitlines():
        line = raw.strip()
        if line.startswith('|'):
            if not in_table:
                parts.append('<table><tbody>')
                in_table = True
            if set(line.replace('|', '').replace('-', '').replace(':', '').replace(' ', '')) == set():
                continue
            cells = [cell.strip() for cell in line.strip('|').split('|')]
            parts.append('<tr>' + ''.join('<td>' + _inline_html(cell) + '</td>' for cell in cells) + '</tr>')
            continue
        elif in_table:
            parts.append('</tbody></table>')
            in_table = False
        if in_list and not line.startswith('- '):
            parts.append('</ul>')
            in_list = False
        if not line:
            continue
        if line.startswith('# '):
            parts.append('<h1>' + _inline_html(line[2:]) + '</h1>')
        elif line.startswith('## '):
            parts.append('<h2>' + _inline_html(line[3:]) + '</h2>')
        elif line.startswith('### '):
            parts.append('<h3>' + _inline_html(line[4:]) + '</h3>')
        elif line.startswith('> '):
            parts.append('<blockquote>' + _inline_html(line[2:]) + '</blockquote>')
        elif line.startswith('- '):
            if not in_list:
                parts.append('<ul>')
                in_list = True
            parts.append('<li>' + _inline_html(line[2:]) + '</li>')
        else:
            parts.append('<p>' + _inline_html(line) + '</p>')
    if in_list:
        parts.append('</ul>')
    if in_table:
        parts.append('</tbody></table>')
    title = escape(data['business_name'] + ' — KLH Business Reality Report (Draft)')
    return "<!doctype html><html><head><meta charset='utf-8'><title>" + title + "</title><style>body{font:15px/1.55 Arial,sans-serif;color:#17212b;max-width:900px;margin:40px auto;padding:0 28px}h1,h2,h3{color:#123a4a}h2{border-bottom:1px solid #ccd6dc;padding-bottom:5px}table{border-collapse:collapse;width:100%;margin:12px 0}td{border:1px solid #ccd6dc;padding:7px;text-align:left}blockquote{border-left:4px solid #d39b2a;margin:12px 0;padding:8px 14px;background:#fff8e7}@media print{body{margin:15mm;max-width:none}h1,h2,h3{page-break-after:avoid}tr{page-break-inside:avoid}}</style></head><body><main>" + ''.join(parts) + "</main></body></html>"


st.set_page_config(page_title="KLH Business Reality", page_icon="🧭", layout="wide")
initialize_database()

st.title("🧭 KLH Business Reality")
st.caption("Restaurant operations assessment · Methodology v" + METHODOLOGY_VERSION)
st.info(
    "A structured consulting assessment for independent restaurants, cafés and takeaways. "
    "Record what the evidence supports; missing evidence is not a low score."
)

businesses = list_businesses()
assessments = list_assessments()

with st.sidebar:
    st.header("Business Reality")
    st.caption("Separate workspace and local database")
    if assessments:
        labels = {
            f"{row['business_name']} · {row['assessment_date']} · {row['title']} · #{row['id']}": row["id"]
            for row in assessments
        }
        current = st.session_state.get("br_assessment_id")
        options = list(labels)
        default_index = next((i for i, label in enumerate(options) if labels[label] == current), 0)
        selected = st.selectbox("Open assessment", options, index=default_index, key="br_open_assessment")
        st.session_state["br_assessment_id"] = labels[selected]
    st.divider()
    st.caption("Currency: South African Rand (ZAR)")
    st.caption("This is an operational review, not an audit or compliance certification.")

# Setup forms stay available alongside the active assessment.
with st.expander("Add a restaurant", expanded=not businesses):
    with st.form("br_business_form", clear_on_submit=True):
        b1, b2 = st.columns(2)
        with b1:
            business_name = st.text_input("Business name *")
            trading_name = st.text_input("Trading name (if different)")
        with b2:
            business_type = st.selectbox("Business type", ["Restaurant", "Café", "Takeaway", "Other hospitality"])
            location = st.text_input("Town / area (optional)")
        business_notes = st.text_area("Notes (optional)", height=70)
        if st.form_submit_button("Save restaurant", type="primary"):
            if not business_name.strip():
                st.error("Enter a business name.")
            else:
                create_business(business_name, trading_name, business_type, location, business_notes)
                st.success("Restaurant profile saved in the Business Reality database.")
                st.rerun()

businesses = list_businesses()
if businesses:
    with st.expander("Start an assessment", expanded=not assessments):
        with st.form("br_assessment_form", clear_on_submit=True):
            business_options = {f"{row['name']} · {row['business_type']} · #{row['id']}": row["id"] for row in businesses}
            chosen_business = st.selectbox("Restaurant", list(business_options))
            title = st.text_input("Assessment title", value="Business Reality Assessment")
            a1, a2, a3 = st.columns(3)
            with a1:
                assessment_date = st.date_input("Assessment date", value=date.today())
            with a2:
                period_start = st.date_input("Trading period from", value=None)
            with a3:
                period_end = st.date_input("Trading period to", value=None)
            scope_notes = st.text_area("Agreed scope / limitations", height=70)
            if st.form_submit_button("Create assessment", type="primary"):
                assessment_id = create_assessment(
                    business_options[chosen_business],
                    title or "Business Reality Assessment",
                    assessment_date.isoformat(),
                    period_start.isoformat() if period_start else "",
                    period_end.isoformat() if period_end else "",
                    scope_notes,
                )
                st.session_state["br_assessment_id"] = assessment_id
                st.success("Assessment created with the v" + METHODOLOGY_VERSION + " question set.")
                st.rerun()

assessments = list_assessments()
if not assessments:
    st.subheader("Start here")
    st.write("Add a restaurant profile, then create an assessment. The existing expense tracker and Vision Lab remain separate and unchanged.")
    st.stop()

assessment_id = st.session_state.get("br_assessment_id")
if not assessment_id or not any(row["id"] == assessment_id for row in assessments):
    assessment_id = assessments[0]["id"]
    st.session_state["br_assessment_id"] = assessment_id
assessment = get_assessment(int(assessment_id))
if not assessment:
    st.error("This assessment could not be loaded from the Business Reality database.")
    st.stop()

responses = {row["question_id"]: row for row in assessment["responses"]}
scorecard = calculate_scorecard(responses)
open_risks = [risk for risk in assessment["risks"] if risk["status"] != "Resolved"]

st.divider()
header_left, header_right = st.columns([3, 1])
with header_left:
    st.subheader(assessment["business_name"])
    st.caption(
        f"{assessment['title']} · {assessment['assessment_date']} · "
        f"Methodology v{assessment['methodology_version']} · Status: {assessment['status']}"
    )
with header_right:
    status_choice = st.selectbox(
        "Assessment status",
        ["Draft", "In progress", "Ready for review"],
        index=["Draft", "In progress", "Ready for review"].index(assessment["status"]),
        key=f"br_status_{assessment_id}",
    )
    if status_choice != assessment["status"] and st.button("Save status", key=f"br_save_status_{assessment_id}"):
        set_assessment_status(int(assessment_id), status_choice)
        st.rerun()

metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Overall score", f"{scorecard['overall_score']:.2f} / 5" if scorecard["overall_score"] is not None else "Not assessed")
metric2.metric("Assessed dimension weight", f"{scorecard['assessed_weight']:.0f}%")
metric3.metric("Weighted question coverage", f"{scorecard['weighted_question_coverage']:.0f}%")
metric4.metric("Open critical / high risks", str(sum(1 for r in open_risks if r["severity"] in ("Critical", "High"))))
if scorecard["is_provisional"]:
    st.warning("Provisional score: not all applicable weighted questions have been assessed. Show coverage and evidence limitations with every result.")
if open_risks:
    st.warning(f"There are {len(open_risks)} unresolved risk flag(s). Risk flags are reported separately and do not change the score.")

questions_tab, score_tab, financial_tab, risks_tab, actions_tab, report_tab = st.tabs(
    ["Questions & evidence", "Scorecard", "Financials", "Critical risks", "Findings & actions", "Report"]
)

with questions_tab:
    st.markdown("#### Record question-level findings")
    st.caption("Scores require evidence. Use Not evaluated when information is insufficient and Not applicable only when the question genuinely does not apply.")
    dimension_labels = {f"{d.name} · {d.weight}%": d.key for d in DIMENSIONS}
    chosen_dimension = st.selectbox("Assessment area", list(dimension_labels), key=f"br_dimension_{assessment_id}")
    dimension_key = dimension_labels[chosen_dimension]
    with st.form(f"br_responses_{assessment_id}_{dimension_key}"):
        values = {}
        for question in QUESTIONS_BY_DIMENSION[dimension_key]:
            old = responses.get(question.id, {})
            st.markdown(f"**{question.id}** — {question.text}")
            c1, c2, c3 = st.columns([1.2, 1.4, 1.2])
            old_state = old.get("evaluation_status", "not_evaluated")
            old_score = old.get("score")
            score_options = ["Not evaluated", "Not applicable", "1 — Critical", "2 — Weak", "3 — Functional", "4 — Good", "5 — Strong"]
            selected_score = "Not evaluated"
            if old_state == "not_applicable":
                selected_score = "Not applicable"
            elif old_state == "scored" and old_score:
                selected_score = score_options[int(old_score) + 1]
            with c1:
                score_value = st.selectbox("Score / evaluation", score_options, index=score_options.index(selected_score), key=f"br_score_{assessment_id}_{question.id}")
            with c2:
                old_evidence = old.get("evidence_type", "Not assessed")
                evidence_value = st.selectbox("Evidence type", EVIDENCE_TYPES, index=EVIDENCE_TYPES.index(old_evidence) if old_evidence in EVIDENCE_TYPES else 4, key=f"br_evidence_{assessment_id}_{question.id}")
            with c3:
                old_confidence = old.get("confidence", "Insufficient")
                confidence_value = st.selectbox("Confidence", CONFIDENCE_LEVELS, index=CONFIDENCE_LEVELS.index(old_confidence) if old_confidence in CONFIDENCE_LEVELS else 3, key=f"br_confidence_{assessment_id}_{question.id}")
            source_value = st.text_input("Source / record and period reviewed", value=old.get("evidence_source", ""), key=f"br_source_{assessment_id}_{question.id}", placeholder="e.g. POS report, 1–30 June 2026")
            note_value = st.text_input("Limitation or follow-up needed", value=old.get("limitation", ""), key=f"br_limit_{assessment_id}_{question.id}")
            st.divider()
            values[question.id] = (score_value, evidence_value, confidence_value, source_value, note_value)
        if st.form_submit_button("Save this assessment area", type="primary"):
            unsupported = [
                question_id for question_id, (score_value, evidence_value, confidence_value, source_value, _) in values.items()
                if score_value.startswith(("1 ", "2 ", "3 ", "4 ", "5 "))
                and (evidence_value == "Not assessed" or confidence_value == "Insufficient" or not source_value.strip())
            ]
            if unsupported:
                st.error("Before scoring a question, select an evidence type and confidence level and record the source or observation.")
            else:
                for question_id, (score_value, evidence_value, confidence_value, source_value, note_value) in values.items():
                    if score_value.startswith(("1 ", "2 ", "3 ", "4 ", "5 ")):
                        state = "scored"
                        score = int(score_value[0])
                    elif score_value == "Not applicable":
                        state, score = "not_applicable", None
                    else:
                        state, score = "not_evaluated", None
                    save_response(
                        int(assessment_id), question_id, score, state, evidence_value, confidence_value,
                        evidence_source=source_value, limitation=note_value,
                    )
                st.success("Assessment area saved.")
                st.rerun()

with score_tab:
    st.markdown("#### Weighted scorecard")
    st.caption("Dimension averages use scored questions only. Not-applicable questions are excluded from coverage denominators. The overall score normalizes across dimensions with at least one scored question.")
    score_rows = []
    for row in scorecard["dimensions"]:
        score_rows.append({
            "Dimension": row["name"],
            "Weight": f"{row['weight']}%",
            "Average": f"{row['average']:.2f} / 5" if row["average"] is not None else "Not assessed",
            "Scored": row["scored_count"],
            "Applicable": row["applicable_count"],
            "Question coverage": f"{row['coverage'] * 100:.0f}%" if row["coverage"] is not None else "N/A",
            "Weighted contribution": f"{row['weighted_contribution']:.2f}" if row["weighted_contribution"] is not None else "—",
        })
        if row["coverage"] is not None:
            st.progress(row["coverage"], text=f"{row['name']}: {row['coverage'] * 100:.0f}% question coverage")
    st.dataframe(score_rows, hide_index=True, use_container_width=True)
    st.caption("Indicative bands: 1.0–1.9 Critical weaknesses · 2.0–2.9 Needs substantial improvement · 3.0–3.6 Functional with clear gaps · 3.7–4.4 Well managed in assessed areas · 4.5–5.0 Strong in assessed areas. These are internal descriptions, not industry benchmarks.")
    st.warning("Do not issue a headline rating without showing coverage, confidence limitations, and critical risk flags.")

with financial_tab:
    st.markdown("#### Operational financial calculations")
    st.caption("Use aligned periods and definitions. Enter net sales excluding VAT where applicable. Do not use these calculations as statutory accounts or tax advice.")
    saved = assessment["financial_inputs"]
    def number_value(key: str):
        value = saved.get(key)
        return float(value) if value is not None else None
    with st.form(f"br_financials_{assessment_id}"):
        f1, f2 = st.columns(2)
        with f1:
            net_sales = st.number_input("Net sales (R)", min_value=0.0, value=number_value("net_sales"), step=1000.0, format="%.2f")
            opening_stock = st.number_input("Opening stock (R)", min_value=0.0, value=number_value("opening_stock"), step=100.0, format="%.2f")
            purchases = st.number_input("Purchases (R)", min_value=0.0, value=number_value("purchases"), step=100.0, format="%.2f")
            closing_stock = st.number_input("Closing stock (R)", min_value=0.0, value=number_value("closing_stock"), step=100.0, format="%.2f")
            cost_adjustments = st.number_input("COS adjustments (R; enter 0 if none, explain transfers etc.)", value=number_value("cost_adjustments"), step=100.0, format="%.2f")
        with f2:
            labour_cost = st.number_input("Labour cost (R; define inclusions below)", min_value=0.0, value=number_value("labour_cost"), step=100.0, format="%.2f")
            waste_value = st.number_input("Recorded waste value (R)", min_value=0.0, value=number_value("waste_value"), step=100.0, format="%.2f")
            waste_denominator = st.number_input("Waste % denominator (R)", min_value=0.0, value=number_value("waste_denominator"), step=100.0, format="%.2f")
            waste_denominator_label = st.text_input("Waste denominator definition", value=saved.get("waste_denominator_label", ""), placeholder="e.g. food purchases for the same period")
            period_covered = st.text_input("Financial period covered", value=saved.get("period_covered", ""), placeholder="e.g. 1–30 June 2026")
        e1, e2, e3 = st.columns(3)
        with e1:
            financial_evidence = st.selectbox("Evidence type", EVIDENCE_TYPES, index=EVIDENCE_TYPES.index(saved.get("evidence_type", "Not assessed")) if saved.get("evidence_type") in EVIDENCE_TYPES else 4, key=f"br_fin_evidence_{assessment_id}")
        with e2:
            financial_confidence = st.selectbox("Confidence", CONFIDENCE_LEVELS, index=CONFIDENCE_LEVELS.index(saved.get("confidence", "Insufficient")) if saved.get("confidence") in CONFIDENCE_LEVELS else 3, key=f"br_fin_conf_{assessment_id}")
        with e3:
            financial_source = st.text_input("Source records", value=saved.get("evidence_source", ""))
        financial_limitations = st.text_area("Definitions, assumptions or limitations", value=saved.get("limitations", ""), height=70)
        if st.form_submit_button("Save financial inputs", type="primary"):
            save_financial_inputs(int(assessment_id), {
                "net_sales": net_sales, "opening_stock": opening_stock, "purchases": purchases,
                "closing_stock": closing_stock, "cost_adjustments": cost_adjustments,
                "labour_cost": labour_cost, "waste_value": waste_value,
                "waste_denominator": waste_denominator, "waste_denominator_label": waste_denominator_label,
                "currency": "ZAR", "period_covered": period_covered,
                "evidence_type": financial_evidence, "confidence": financial_confidence,
                "evidence_source": financial_source, "limitations": financial_limitations,
            })
            st.success("Financial inputs saved.")
            st.rerun()
    metrics = calculate_financial_metrics(saved)
    m1, m2, m3 = st.columns(3)
    m1.metric("Cost of sales", _money(metrics["cost_of_sales"]))
    m2.metric("COS % of net sales", _percent(metrics["cost_of_sales_pct"]))
    m3.metric("Gross profit", _money(metrics["gross_profit"]))
    m4, m5, m6 = st.columns(3)
    m4.metric("Labour % of net sales", _percent(metrics["labour_pct"]))
    m5.metric("Prime cost", _money(metrics["prime_cost"]))
    m6.metric("Waste %", _percent(metrics["waste_pct"]))
    if saved:
        st.caption(f"Evidence: {saved.get('evidence_type','Not assessed')} · Confidence: {saved.get('confidence','Insufficient')} · Period: {saved.get('period_covered') or 'Not specified'} · Waste denominator: {saved.get('waste_denominator_label') or 'Not specified'}")

with risks_tab:
    st.markdown("#### Critical risk register")
    st.caption("Record serious risks separately from the weighted score. This tool flags issues for follow-up; it does not certify food safety, legal or financial compliance.")
    with st.form(f"br_risk_form_{assessment_id}", clear_on_submit=True):
        r1, r2 = st.columns(2)
        with r1:
            risk_category = st.selectbox("Risk area", RISK_CATEGORIES)
            risk_severity = st.selectbox("Severity", RISK_SEVERITIES)
            risk_description = st.text_area("What is the risk? *")
            risk_evidence_type = st.selectbox("Evidence type", EVIDENCE_TYPES, key=f"br_risk_evidence_{assessment_id}")
        with r2:
            risk_source = st.text_input("Evidence source / observation")
            risk_action = st.text_area("Immediate containment / next step")
            risk_owner = st.text_input("Responsible person")
            risk_due = st.date_input("Review / due date", value=None, key=f"br_risk_due_{assessment_id}")
        if st.form_submit_button("Add risk flag", type="primary"):
            if not risk_description.strip():
                st.error("Describe the risk before saving.")
            else:
                create_risk(int(assessment_id), {
                    "category": risk_category, "severity": risk_severity, "description": risk_description,
                    "evidence_type": risk_evidence_type, "evidence_source": risk_source,
                    "immediate_action": risk_action, "owner": risk_owner,
                    "due_date": risk_due.isoformat() if risk_due else "",
                })
                st.success("Risk recorded separately from the scorecard.")
                st.rerun()
    for risk in assessment["risks"]:
        with st.container(border=True):
            st.markdown(f"**{risk['severity']} · {risk['category']} · {risk['status']}**")
            st.write(risk["description"])
            st.caption(f"Evidence: {risk['evidence_type']} · {risk['evidence_source'] or 'Source not recorded'} · Owner: {risk['owner'] or 'Unassigned'} · Due/review: {risk['due_date'] or 'Not set'}")
            if risk["immediate_action"]:
                st.write("Next step: " + risk["immediate_action"])
            if risk["status"] != "Resolved" and st.button("Mark resolved", key=f"br_resolve_risk_{risk['id']}"):
                update_risk_status(risk["id"], "Resolved")
                st.rerun()

with actions_tab:
    st.markdown("#### Findings")
    with st.form(f"br_finding_form_{assessment_id}", clear_on_submit=True):
        finding_title = st.text_input("Finding title *")
        finding_dimension = st.selectbox("Related dimension", ["Unassigned"] + [d.key for d in DIMENSIONS], format_func=lambda key: "Unassigned" if key == "Unassigned" else next(d.name for d in DIMENSIONS if d.key == key))
        finding_priority = st.selectbox("Priority", ["Urgent", "Important", "Opportunity"])
        finding_problem = st.text_area("Problem / factual statement")
        finding_evidence, finding_confidence = st.columns(2)
        with finding_evidence:
            finding_evidence_type = st.selectbox("Evidence class", EVIDENCE_TYPES, key=f"br_finding_evidence_{assessment_id}")
        with finding_confidence:
            finding_conf = st.selectbox("Confidence", CONFIDENCE_LEVELS, key=f"br_finding_conf_{assessment_id}")
        finding_evidence_text = st.text_area("Evidence and source")
        finding_impact = st.text_area("Impact (quantify only where supported)")
        finding_root = st.text_area("Root cause to investigate")
        finding_recommendation = st.text_area("Recommendation")
        finding_owner, finding_timeframe = st.columns(2)
        with finding_owner:
            finding_responsible = st.text_input("Responsible person")
        with finding_timeframe:
            finding_due = st.text_input("Timeframe", placeholder="e.g. within 14 days")
        finding_measure = st.text_input("Success measure")
        if st.form_submit_button("Save finding", type="primary"):
            if not finding_title.strip():
                st.error("Give the finding a title.")
            else:
                create_finding(int(assessment_id), {
                    "dimension_key": "" if finding_dimension == "Unassigned" else finding_dimension,
                    "title": finding_title, "problem": finding_problem,
                    "evidence": finding_evidence_text, "evidence_type": finding_evidence_type,
                    "confidence": finding_conf, "impact": finding_impact,
                    "root_cause_to_investigate": finding_root, "recommendation": finding_recommendation,
                    "priority": finding_priority, "owner": finding_responsible,
                    "timeframe": finding_due, "success_measure": finding_measure,
                })
                st.success("Finding saved.")
                st.rerun()
    if assessment["findings"]:
        for finding in assessment["findings"]:
            with st.container(border=True):
                st.markdown(f"**{finding['priority']} · {finding['title']}**")
                if finding["problem"]:
                    st.write(finding["problem"])
                st.caption(f"Evidence: {finding['evidence_type']} · Confidence: {finding['confidence']}")
                if finding["evidence"]:
                    st.write("Evidence: " + finding["evidence"])
                if finding["impact"]:
                    st.write("Impact: " + finding["impact"])
                if finding["root_cause_to_investigate"]:
                    st.write("Root cause to investigate: " + finding["root_cause_to_investigate"])
                if finding["recommendation"]:
                    st.write("Recommendation: " + finding["recommendation"])
                st.caption(f"Owner: {finding['owner'] or 'Unassigned'} · Timeframe: {finding['timeframe'] or 'Not set'} · Measure: {finding['success_measure'] or 'Not set'}")
    st.divider()
    st.markdown("#### 30/60/90-day actions")
    finding_options = {f"#{f['id']} · {f['title']}": f["id"] for f in assessment["findings"]}
    with st.form(f"br_action_form_{assessment_id}", clear_on_submit=True):
        action_text = st.text_area("Action *")
        action_phase = st.selectbox("Plan period", ["First 30 days", "Days 31-60", "Days 61-90", "Later"])
        action_finding_label = st.selectbox("Related finding", ["None"] + list(finding_options))
        action_owner = st.text_input("Owner")
        action_due = st.date_input("Deadline", value=None, key=f"br_action_due_{assessment_id}")
        action_measure = st.text_input("Measurable outcome")
        if st.form_submit_button("Add action"):
            if not action_text.strip():
                st.error("Describe the action.")
            else:
                create_action(int(assessment_id), {
                    "finding_id": finding_options.get(action_finding_label), "phase": action_phase,
                    "action": action_text, "owner": action_owner,
                    "due_date": action_due.isoformat() if action_due else "", "measure": action_measure,
                })
                st.success("Action added.")
                st.rerun()
    for action in assessment["actions"]:
        with st.container(border=True):
            st.markdown(f"**{action['phase']} · {action['status']}** — {action['action']}")
            st.caption(f"Owner: {action['owner'] or 'Unassigned'} · Deadline: {action['due_date'] or 'Not set'} · Measure: {action['measure'] or 'Not set'}")
            new_status = st.selectbox("Action status", ["Not started", "In progress", "Complete", "Blocked"], index=["Not started", "In progress", "Complete", "Blocked"].index(action["status"]), key=f"br_action_status_{action['id']}")
            if new_status != action["status"] and st.button("Save action status", key=f"br_action_save_{action['id']}"):
                update_action_status(action["id"], new_status)
                st.rerun()

with report_tab:
    st.markdown("#### Assessment report preview")
    st.caption("Draft report · review factual accuracy, scope and evidence before issuing to a client.")
    report_text = build_report(assessment, scorecard)
    st.markdown(report_text)
    report_html = markdown_report_html(assessment, scorecard, report_text)
    st.download_button(
        "Download printable HTML report",
        data=report_html,
        file_name=f"KLH_Business_Reality_Assessment_{assessment_id}.html",
        mime="text/html",
        key=f"br_download_report_{assessment_id}",
    )
    st.caption("Open the downloaded HTML in a browser and use Print → Save as PDF when you are ready. It remains marked as a draft until you review and issue it.")
