import streamlit as st
import datetime
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from services.expense_service import (
    get_all_expenses,
    get_monthly_metrics,
    get_budgets,
    set_budget,
    delete_expense,
    get_expense_details,
    is_supabase_ready
)

st.set_page_config(
    page_title="Expense Dashboard | Price & Expense Tracker",
    page_icon="📊",
    layout="wide"
)

# Sidebar connection status
with st.sidebar:
    st.header("⚡ System Status")
    if is_supabase_ready():
        st.success("🟢 Supabase Cloud Active")
    else:
        st.info("💾 Local High-Speed DB Active (Offline Ready)")

    st.divider()
    st.caption("Currency: **South African Rand (ZAR - R)**")

st.title("📊 Expense Dashboard & Analytics")
st.caption("Track your spending, monitor category budgets, and analyze costs in South African Rands (R).")

# Date filtering
col_date1, col_date2 = st.columns([1, 3])
with col_date1:
    today = datetime.date.today()
    selected_year = st.selectbox("Year", options=[today.year, today.year - 1], index=0)
    selected_month = st.selectbox("Month", options=list(range(1, 13)), index=today.month - 1, format_func=lambda m: datetime.date(2026, m, 1).strftime("%B"))

# Fetch monthly metrics
metrics = get_monthly_metrics(selected_year, selected_month)
total_spend = metrics["total_spend"]
tx_count = metrics["tx_count"]
avg_spend = metrics["avg_spend"]
pct_change = metrics["pct_change"]
category_totals = metrics["categories"]
budgets = get_budgets()

# Top KPI row
m1, m2, m3, m4 = st.columns(4)

delta_color = "inverse" if pct_change > 0 else "normal"
delta_str = f"{pct_change:+.1f}% vs last month" if metrics["prev_month_total"] > 0 else None

m1.metric("Total Spent", f"R {total_spend:,.2f}", delta=delta_str, delta_color=delta_color)
m2.metric("Receipts & Invoices", f"{tx_count}")
m3.metric("Avg / Transaction", f"R {avg_spend:,.2f}")

total_budget = sum(budgets.values())
budget_used_pct = (total_spend / total_budget * 100) if total_budget > 0 else 0
m4.metric("Total Monthly Budget", f"R {total_budget:,.2f}", f"{budget_used_pct:.1f}% used")

st.divider()

# Visual charts row
tab_overview, tab_budgets, tab_transactions = st.tabs(["📈 Spending Breakdown", "🎯 Budget Health", "📋 Transactions Ledger"])

with tab_overview:
    c_left, c_right = st.columns([1, 1])

    with c_left:
        st.subheader("Category Distribution")
        if category_totals:
            df_cat = pd.DataFrame([
                {"Category": k, "Total (R)": v} for k, v in category_totals.items()
            ])
            fig_pie = px.pie(
                df_cat,
                names="Category",
                values="Total (R)",
                hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Safe
            )
            fig_pie.update_traces(textposition='inside', textinfo='percent+label')
            fig_pie.update_layout(margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No expense data recorded for this month yet. Scan a receipt to get started!")

    with c_right:
        st.subheader("Category Totals (Rands)")
        if category_totals:
            df_bar = pd.DataFrame([
                {"Category": k, "Amount (R)": v} for k, v in sorted(category_totals.items(), key=lambda x: x[1], reverse=True)
            ])
            fig_bar = px.bar(
                df_bar,
                x="Category",
                y="Amount (R)",
                color="Category",
                text="Amount (R)",
                color_discrete_sequence=px.colors.qualitative.Prism
            )
            fig_bar.update_traces(texttemplate='R %{text:,.2f}', textposition='outside')
            fig_bar.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("Upload your first slip in the 'Scan Receipt' tab to see visual breakdowns.")

with tab_budgets:
    st.subheader("Monthly Category Budgets (ZAR)")
    st.caption("Keep your living costs in check. Category progress turns orange at 80% and red if exceeded.")

    col_b1, col_b2 = st.columns([2, 1])

    with col_b1:
        for cat, limit in budgets.items():
            spent = category_totals.get(cat, 0.0)
            pct = min(spent / limit, 1.0) if limit > 0 else 0.0
            ratio_pct = (spent / limit * 100) if limit > 0 else 0

            status_color = "🟢"
            if ratio_pct >= 100:
                status_color = "🔴"
            elif ratio_pct >= 80:
                status_color = "🟠"

            st.write(f"**{status_color} {cat}**: R {spent:,.2f} of R {limit:,.2f} ({ratio_pct:.1f}%)")
            st.progress(pct)

    with col_b2:
        with st.expander("⚙️ Adjust Monthly Budgets"):
            with st.form("budget_form"):
                cat_to_edit = st.selectbox("Category", options=list(budgets.keys()) + ["New Category..."])
                if cat_to_edit == "New Category...":
                    cat_name = st.text_input("New Category Name")
                else:
                    cat_name = cat_to_edit
                new_limit = st.number_input("Monthly Limit (R)", min_value=100.0, max_value=100000.0, value=float(budgets.get(cat_name, 2000.0)), step=100.0)
                submit_budget = st.form_submit_button("Save Budget", type="primary")
                if submit_budget and cat_name:
                    set_budget(cat_name.strip(), new_limit)
                    st.success(f"Updated {cat_name} budget to R {new_limit:,.2f}!")
                    st.rerun()

with tab_transactions:
    st.subheader("All Scanned & Logged Receipts")

    all_exp = get_all_expenses(limit=150)
    if all_exp:
        df_exp = pd.DataFrame(all_exp)

        # Filters
        f1, f2 = st.columns(2)
        with f1:
            search_vendor = st.text_input("Filter by Vendor / Store", "")
        with f2:
            cats = ["All"] + sorted(list(set(df_exp["category"].dropna())))
            filter_cat = st.selectbox("Filter Category", cats)

        filtered_df = df_exp
        if search_vendor:
            filtered_df = filtered_df[filtered_df["vendor_name"].str.contains(search_vendor, case=False, na=False)]
        if filter_cat != "All":
            filtered_df = filtered_df[filtered_df["category"] == filter_cat]

        show_cols = ["date", "vendor_name", "category", "total_amount", "payment_method", "invoice_number"]
        display_df = filtered_df[[c for c in show_cols if c in filtered_df.columns]].copy()
        display_df.rename(columns={
            "date": "Date",
            "vendor_name": "Store / Vendor",
            "category": "Category",
            "total_amount": "Total (R)",
            "payment_method": "Method",
            "invoice_number": "Slip #"
        }, inplace=True)

        st.dataframe(
            display_df.style.format({"Total (R)": "R {:,.2f}"}),
            use_container_width=True
        )

        # Inspect / Delete
        st.divider()
        st.write("##### View Line Items or Delete Receipt")
        exp_options = {f"{r['date']} - {r['vendor_name']} (R {r['total_amount']:,.2f})": r['id'] for r in filtered_df.to_dict('records')}
        if exp_options:
            selected_label = st.selectbox("Select Receipt to Inspect", list(exp_options.keys()))
            selected_id = exp_options[selected_label]

            col_view, col_del = st.columns([3, 1])
            with col_view:
                details = get_expense_details(selected_id)
                if details and details.get("items"):
                    st.write("**Itemized Line Items:**")
                    df_items = pd.DataFrame(details["items"])
                    df_items_display = df_items[["description", "quantity", "unit_price", "total_price"]].copy()
                    df_items_display.rename(columns={
                        "description": "Item",
                        "quantity": "Qty",
                        "unit_price": "Unit Price (R)",
                        "total_price": "Total (R)"
                    }, inplace=True)
                    st.table(df_items_display.style.format({"Unit Price (R)": "R {:,.2f}", "Total (R)": "R {:,.2f}"}))
                elif details:
                    st.caption("No individual line items parsed for this receipt.")

            with col_del:
                if st.button("🗑️ Delete Receipt", type="secondary", key="btn_del_rec"):
                    delete_expense(selected_id)
                    st.success("Deleted receipt.")
                    st.rerun()

        # Download CSV
        csv_data = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Ledger to CSV",
            data=csv_data,
            file_name=f"expenses_{datetime.date.today().isoformat()}.csv",
            mime="text/csv"
        )
    else:
        st.info("No expenses found. Head over to '🧾 Scan Receipt' to log your first slip!")
