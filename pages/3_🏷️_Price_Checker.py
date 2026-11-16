import streamlit as st
import pandas as pd
import plotly.express as px

from services.price_service import (
    get_complete_product_price_intelligence,
    search_open_food_facts_text,
    lookup_open_food_facts_barcode,
    SA_GROCERY_BENCHMARKS
)
from services.expense_service import is_supabase_ready

st.set_page_config(
    page_title="Price Checker | Price & Expense Tracker",
    page_icon="🏷️",
    layout="wide"
)

with st.sidebar:
    st.header("⚡ System Status")
    if is_supabase_ready():
        st.success("🟢 Supabase Connected")
    else:
        st.info("💾 Local Storage Active")
    st.divider()
    st.caption("Currency: **Rands (R)**")

st.title("🏷️ Product Price Checker")
st.caption("Check prices across your past receipts, compare South African retail benchmarks, and lookup Open Food Facts.")

# Quick suggestions
st.write("##### Quick Search Suggestions:")
quick_cols = st.columns(len(SA_GROCERY_BENCHMARKS))
for i, item_name in enumerate(SA_GROCERY_BENCHMARKS.keys()):
    if quick_cols[i].button(item_name.title(), key=f"q_{i}"):
        st.session_state["search_query"] = item_name

default_q = st.session_state.get("search_query", "fresh milk 2l")

c_search, c_barcode = st.columns([2, 1])
with c_search:
    search_input = st.text_input("Search Product by Name / Keyword", value=default_q)
with c_barcode:
    barcode_input = st.text_input("Or Enter Barcode (EAN/UPC)", placeholder="e.g. 6001007001234")

if st.button("🔍 Search & Compare Prices", type="primary") or search_input:
    query = search_input.strip()
    barcode = barcode_input.strip() if barcode_input.strip() else None

    with st.spinner("Analyzing price intelligence..."):
        intel = get_complete_product_price_intelligence(query=query, barcode=barcode)

    # -------------------------------------------------------------------------
    # Display Product Details if found via Open Food Facts
    # -------------------------------------------------------------------------
    off = intel.get("off_details")
    if off:
        with st.container():
            c1, c2 = st.columns([1, 4])
            with c1:
                if off.get("image_url"):
                    st.image(off["image_url"], width=120)
                else:
                    st.write("🖼️ *No image*")
            with c2:
                st.subheader(off.get("product_name", "Product"))
                st.write(f"**Brand**: {off.get('brand')} | **Packaging**: {off.get('quantity') or 'N/A'}")
                if off.get("nutriscore"):
                    st.badge(f"Nutri-Score: {off['nutriscore']}")
        st.divider()

    # -------------------------------------------------------------------------
    # Personal Scanned Price History
    # -------------------------------------------------------------------------
    st.subheader(f"📊 Your Receipt History for '{query}'")
    history = intel.get("price_history", [])

    if history:
        k1, k2, k3 = st.columns(3)
        min_p = intel.get("min_price")
        max_p = intel.get("max_price")
        avg_p = intel.get("avg_price")

        k1.metric("Lowest Price Paid", f"R {min_p:,.2f}", f"at {intel.get('min_store')}")
        k2.metric("Average Price", f"R {avg_p:,.2f}")
        k3.metric("Highest Price Paid", f"R {max_p:,.2f}", f"at {intel.get('max_store')}", delta_color="inverse")

        df_hist = pd.DataFrame(history)
        df_hist_show = df_hist[["date", "vendor_name", "description", "quantity", "unit_price", "total_price"]].copy()
        df_hist_show.rename(columns={
            "date": "Date",
            "vendor_name": "Store",
            "description": "Item",
            "quantity": "Qty",
            "unit_price": "Unit Price (R)",
            "total_price": "Total (R)"
        }, inplace=True)

        st.dataframe(
            df_hist_show.style.format({"Unit Price (R)": "R {:,.2f}", "Total (R)": "R {:,.2f}"}),
            use_container_width=True
        )

        # Chart
        if len(history) > 1:
            fig_hist = px.bar(
                df_hist,
                x="vendor_name",
                y="unit_price",
                color="vendor_name",
                title=f"Price Comparison by Store for '{query}'",
                text="unit_price"
            )
            fig_hist.update_traces(texttemplate='R %{text:,.2f}', textposition='outside')
            fig_hist.update_layout(yaxis_title="Unit Price in Rands", xaxis_title="Store", showlegend=False)
            st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.info(f"You haven't logged any receipts containing '{query}' yet. Once you scan slips with this item, your personal price trends will show here!")

    # -------------------------------------------------------------------------
    # Retail Benchmark Comparison
    # -------------------------------------------------------------------------
    st.divider()
    st.subheader("🛒 South African Supermarket Benchmark")
    benchmark = intel.get("benchmark")
    if benchmark:
        prices_dict = benchmark["prices"]
        st.write(f"Estimated baseline retail prices for **{benchmark['item'].title()}** across major chains:")

        cols = st.columns(len(prices_dict))
        sorted_stores = sorted(prices_dict.items(), key=lambda x: x[1])
        cheapest_store, cheapest_price = sorted_stores[0]

        for idx, (store, price) in enumerate(sorted_stores):
            is_best = (store == cheapest_store)
            with cols[idx]:
                st.metric(
                    label=f"{'⭐ ' if is_best else ''}{store}",
                    value=f"R {price:,.2f}",
                    delta="Best Price" if is_best else f"+R {(price - cheapest_price):.2f}",
                    delta_color="normal" if is_best else "inverse"
                )

        # Bar chart
        df_bench = pd.DataFrame([{"Store": s, "Price (R)": p} for s, p in sorted_stores])
        fig_bench = px.bar(
            df_bench,
            x="Store",
            y="Price (R)",
            color="Store",
            text="Price (R)",
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        fig_bench.update_traces(texttemplate='R %{text:,.2f}', textposition='outside')
        fig_bench.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig_bench, use_container_width=True)
    else:
        st.caption("No standard benchmark match found. You can add this item to your receipts to train your personal price index.")
