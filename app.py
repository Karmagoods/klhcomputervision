import datetime
import streamlit as st
from services.expense_service import get_monthly_metrics, get_all_expenses, is_supabase_ready

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Price Checker & Expense Tracker",
    page_icon="💰",
    layout="wide"
)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:
    st.header("⚡ System Status")
    if is_supabase_ready():
        st.success("🟢 Supabase Connected")
    else:
        st.info("💾 Local Storage Active (Offline Ready)")

    st.divider()
    st.markdown("""
    **Navigation Quick Links:**
    - 📊 [Dashboard](pages/1_📊_Dashboard.py)
    - 🧾 [Scan Receipt](pages/2_🧾_Scan_Receipt.py)
    - 🏷️ [Price Checker](pages/3_🏷️_Price_Checker.py)
    - 📍 [Best Price Nearby](pages/4_📍_Best_Price_Nearby.py)
    - 🧪 [Vision Lab](pages/5_🧪_Vision_Lab.py)
    - 🧭 [Business Reality](pages/6_🧭_Business_Reality.py)
    """)
    st.divider()
    st.caption("Default Currency: **South African Rand (ZAR - R)**")

# --------------------------------------------------
# Main Header
# --------------------------------------------------
st.title("💰 Smart Price & Expense Tracker")
st.markdown("Your private, zero-cost AI assistant to **track personal living expenses**, **compare grocery prices**, and **find the best deals nearby** in South African Rands (R).")

st.divider()

# --------------------------------------------------
# Snapshot Metrics
# --------------------------------------------------
today = datetime.date.today()
metrics = get_monthly_metrics(today.year, today.month)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Spent This Month", f"R {metrics['total_spend']:,.2f}")
k2.metric("Receipts Logged", f"{metrics['tx_count']}")
k3.metric("Daily Average", f"R {metrics['avg_spend']:,.2f}")

top_cat = "None"
if metrics["categories"]:
    top_cat = sorted(metrics["categories"].items(), key=lambda x: x[1], reverse=True)[0][0]
k4.metric("Top Spend Category", top_cat)

st.divider()

# --------------------------------------------------
# Quick Action Cards
# --------------------------------------------------
st.subheader("🚀 Quick Actions")

col1, col2, col3, col4 = st.columns(4)

with col1:
    with st.container(border=True):
        st.markdown("### 🧾 Scan Receipt")
        st.write("Snap or upload a till slip. Gemini Flash reads line items, unit prices, and tax in Rands.")
        if st.button("Open Scanner →", key="act_scan", use_container_width=True):
            st.switch_page("pages/2_🧾_Scan_Receipt.py")

with col2:
    with st.container(border=True):
        st.markdown("### 📊 Dashboard")
        st.write("Analyze category spending, set monthly limits, and keep living costs under budget.")
        if st.button("Open Dashboard →", key="act_dash", use_container_width=True):
            st.switch_page("pages/1_📊_Dashboard.py")

with col3:
    with st.container(border=True):
        st.markdown("### 🏷️ Price Checker")
        st.write("Look up products, barcodes, and see historical prices from your past purchases.")
        if st.button("Check Prices →", key="act_price", use_container_width=True):
            st.switch_page("pages/3_🏷️_Price_Checker.py")

with col4:
    with st.container(border=True):
        st.markdown("### 📍 Best Price Nearby")
        st.write("Find grocery stores in your area and calculate the cheapest shopping basket.")
        if st.button("Find Stores →", key="act_nearby", use_container_width=True):
            st.switch_page("pages/4_📍_Best_Price_Nearby.py")

st.divider()

# --------------------------------------------------
# Secondary Vision Lab Access
# --------------------------------------------------
with st.container(border=True):
    col_lab1, col_lab2 = st.columns([3, 1])
    with col_lab1:
        st.markdown("#### 🧪 Secondary Workspace: Computer Vision Lab")
        st.caption("Access the experimental computer vision tools including Roboflow Bar & Pub AI, DeepFace emotion recognition, and OpenCV motion detection.")
    with col_lab2:
        if st.button("Open Vision Lab →", key="act_lab", use_container_width=True):
            st.switch_page("pages/5_🧪_Vision_Lab.py")

# --------------------------------------------------
# Recent Expenses Activity
# --------------------------------------------------
st.divider()
st.subheader("🕒 Recent Activity")
recent = get_all_expenses(limit=5)
if recent:
    for item in recent:
        with st.container():
            c_a, c_b, c_c, c_d = st.columns([1.5, 2, 1.5, 1.5])
            c_a.write(f"📅 **{item.get('date')}**")
            c_b.write(f"🏬 **{item.get('vendor_name')}** ({item.get('category')})")
            c_c.write(f"💳 {item.get('payment_method', 'Card')}")
            c_d.write(f"💵 **R {item.get('total_amount', 0):,.2f}**")
else:
    st.info("No receipts logged yet. Click **'Open Scanner'** above or in the sidebar to add your first till slip!")
