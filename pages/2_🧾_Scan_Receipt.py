import os
import json
import datetime
from PIL import Image
import pandas as pd
import streamlit as st
from pydantic import BaseModel, Field
from typing import List, Optional
from google import genai

from services.expense_service import save_expense, is_supabase_ready
from services.supabase_client import _get_setting

st.set_page_config(
    page_title="AI Receipt Scanner | Price & Expense Tracker",
    page_icon="🧾",
    layout="wide"
)

# -----------------------------------------------------------------------------
# Structured Schema for Gemini Receipt Extraction
# -----------------------------------------------------------------------------
class ReceiptItem(BaseModel):
    description: str = Field(description="Name or description of the purchased item/service")
    quantity: float = Field(default=1.0, description="Quantity purchased")
    unit_price: float = Field(default=0.0, description="Unit price in South African Rands (ZAR)")
    total_price: float = Field(default=0.0, description="Total price for this line item in Rands")
    category: Optional[str] = Field(default="General", description="Subcategory e.g. Bakery, Dairy, Produce, Meat, Household, Beverage")

class ReceiptData(BaseModel):
    vendor_name: str = Field(description="Name of the store, retailer, or business (e.g. Checkers, Pick n Pay, Woolworths, Spar, Shell)")
    invoice_number: Optional[str] = Field(default=None, description="Receipt slip, invoice, or till reference number")
    date: Optional[str] = Field(default=None, description="Date of purchase in YYYY-MM-DD format")
    suggested_category: str = Field(default="Groceries", description="Main expense category: Groceries, Dining & Takeaway, Fuel & Transport, Utilities, Health & Pharmacy, Shopping, Entertainment, Miscellaneous")
    payment_method: Optional[str] = Field(default="Card", description="Payment method: Card, Cash, EFT, or SnapScan")
    line_items: List[ReceiptItem] = Field(default_factory=list, description="Itemized list of items purchased")
    subtotal: Optional[float] = Field(default=None, description="Subtotal amount before VAT/tax")
    tax_amount: Optional[float] = Field(default=None, description="VAT amount (e.g. 15% VAT)")
    total_amount: float = Field(description="Final total balance paid in South African Rands (ZAR)")

# -----------------------------------------------------------------------------
# Gemini Client Setup
# -----------------------------------------------------------------------------
api_key = _get_setting("GEMINI_API_KEY") or _get_setting("GOOGLE_API_KEY")
google_client = None
if api_key:
    try:
        google_client = genai.Client(api_key=api_key)
    except Exception as e:
        st.warning(f"Failed to initialize Gemini Client: {e}")

# -----------------------------------------------------------------------------
# UI Header
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚡ System Status")
    if is_supabase_ready():
        st.success("🟢 Supabase Connected")
    else:
        st.info("💾 Local Storage Active")
    st.divider()
    st.caption("Currency: **Rands (R)**")

st.title("🧾 AI Receipt & Slip Scanner")
st.caption("Snap or upload any paper till slip, receipt, or invoice. Gemini AI parses every item and adds it to your price index.")

input_method = st.radio("Choose Input Method", ["📁 Upload Image", "📸 Take Photo with Camera"], horizontal=True)

uploaded_image = None
if input_method == "📁 Upload Image":
    file = st.file_uploader("Upload Receipt Image", type=["jpg", "jpeg", "png", "webp"], key="file_receipt")
    if file:
        uploaded_image = Image.open(file)
else:
    camera_pic = st.camera_input("Capture Slip", key="cam_receipt")
    if camera_pic:
        uploaded_image = Image.open(camera_pic)

if uploaded_image:
    c_img, c_actions = st.columns([1, 1.4])

    with c_img:
        st.image(uploaded_image, caption="Captured Receipt", use_container_width=True)

    with c_actions:
        st.subheader("Process with Gemini Vision")
        st.write("Gemini Flash will read items, unit prices in Rands, vendor name, and tax.")

        if st.button("✨ Parse Receipt with AI", type="primary", use_container_width=True):
            if not google_client:
                st.error("Google Gemini API Key is missing. Please ensure GOOGLE_API_KEY is configured in .streamlit/secrets.toml or .env.")
            else:
                with st.spinner("Extracting line items and financial data..."):
                    try:
                        prompt = (
                            "Carefully analyze this receipt or invoice. Extract the vendor/store name, "
                            "slip date (YYYY-MM-DD), payment method, line items (item name, quantity, unit price in South African Rands, "
                            "line total in Rands), subtotal, VAT/tax, and the total amount. "
                            "Accurately assign a suggested expense category (e.g. Groceries, Dining & Takeaway, Fuel & Transport, Health & Pharmacy)."
                        )
                        # We use gemini-2.5-flash for fast and accurate multimodal extraction
                        response = google_client.models.generate_content(
                            model="gemini-2.5-flash",
                            contents=[prompt, uploaded_image],
                            config={
                                "response_mime_type": "application/json",
                                "response_schema": ReceiptData,
                            }
                        )
                        parsed = json.loads(response.text)
                        st.session_state["parsed_receipt"] = parsed
                        st.success("Receipt parsed successfully!")
                    except Exception as e:
                        # Fallback attempt with gemini-2.0-flash or gemini-1.5-flash if model name differs
                        try:
                            response = google_client.models.generate_content(
                                model="gemini-2.0-flash",
                                contents=[prompt, uploaded_image],
                                config={
                                    "response_mime_type": "application/json",
                                    "response_schema": ReceiptData,
                                }
                            )
                            parsed = json.loads(response.text)
                            st.session_state["parsed_receipt"] = parsed
                            st.success("Receipt parsed successfully!")
                        except Exception as ex2:
                            st.error(f"Error parsing receipt: {e} | Fallback: {ex2}")

# -----------------------------------------------------------------------------
# Review, Edit, and Save to Supabase
# -----------------------------------------------------------------------------
if "parsed_receipt" in st.session_state:
    st.divider()
    st.header("📋 Review & Commit to Expenses")

    rec = st.session_state["parsed_receipt"]

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        edit_vendor = st.text_input("Store / Vendor Name", value=rec.get("vendor_name", "Supermarket"))
    with r2:
        raw_date = rec.get("date") or datetime.date.today().isoformat()
        try:
            default_d = datetime.date.fromisoformat(raw_date[:10])
        except Exception:
            default_d = datetime.date.today()
        edit_date = st.date_input("Purchase Date", value=default_d)
    with r3:
        categories = ["Groceries", "Dining & Takeaway", "Fuel & Transport", "Utilities", "Health & Pharmacy", "Shopping", "Entertainment", "Miscellaneous"]
        sugg_cat = rec.get("suggested_category", "Groceries")
        cat_idx = categories.index(sugg_cat) if sugg_cat in categories else 0
        edit_category = st.selectbox("Category", categories, index=cat_idx)
    with r4:
        edit_payment = st.selectbox("Payment Method", ["Card", "Cash", "EFT", "SnapScan", "Store Card"], index=0)

    # Line items table
    st.subheader("Itemized Products")
    items_raw = rec.get("line_items", [])
    if items_raw:
        df_edit = pd.DataFrame(items_raw)
        if "description" not in df_edit.columns:
            df_edit["description"] = "Item"
        if "quantity" not in df_edit.columns:
            df_edit["quantity"] = 1.0
        if "unit_price" not in df_edit.columns:
            df_edit["unit_price"] = 0.0
        if "total_price" not in df_edit.columns:
            df_edit["total_price"] = df_edit["quantity"] * df_edit["unit_price"]

        edited_df = st.data_editor(
            df_edit[["description", "quantity", "unit_price", "total_price"]],
            column_config={
                "description": st.column_config.TextColumn("Item Description", required=True),
                "quantity": st.column_config.NumberColumn("Qty", min_value=0.1, step=1.0),
                "unit_price": st.column_config.NumberColumn("Unit Price (R)", format="R %.2f"),
                "total_price": st.column_config.NumberColumn("Line Total (R)", format="R %.2f"),
            },
            num_rows="dynamic",
            use_container_width=True
        )
    else:
        st.info("No individual line items detected. You can record the total amount below.")
        edited_df = pd.DataFrame(columns=["description", "quantity", "unit_price", "total_price"])

    # Financial Summary
    f1, f2, f3 = st.columns(3)
    calc_total = float(edited_df["total_price"].sum()) if not edited_df.empty else float(rec.get("total_amount") or 0.0)
    
    with f1:
        edit_subtotal = st.number_input("Subtotal (R)", value=float(rec.get("subtotal") or (calc_total * 0.85)), step=1.0, format="%.2f")
    with f2:
        edit_tax = st.number_input("VAT 15% (R)", value=float(rec.get("tax_amount") or (calc_total * 0.15)), step=1.0, format="%.2f")
    with f3:
        edit_total = st.number_input("Total Amount (R)", value=float(calc_total or rec.get("total_amount") or 0.0), step=1.0, format="%.2f")

    notes = st.text_input("Notes (Optional)", "")

    # Save button
    col_save, col_clear = st.columns([2, 1])
    with col_save:
        if st.button("💾 Save to Expenses & Price Index", type="primary", use_container_width=True):
            items_to_save = edited_df.to_dict('records') if not edited_df.empty else []
            expense_payload = {
                "vendor_name": edit_vendor,
                "date": edit_date.isoformat(),
                "category": edit_category,
                "payment_method": edit_payment,
                "invoice_number": rec.get("invoice_number", ""),
                "subtotal": edit_subtotal,
                "tax_amount": edit_tax,
                "total_amount": edit_total,
                "notes": notes
            }
            exp_id = save_expense(expense_payload, items_to_save)
            st.success(f"✅ Successfully recorded receipt from **{edit_vendor}** for **R {edit_total:,.2f}**! Added {len(items_to_save)} items to your price index.")
            del st.session_state["parsed_receipt"]
            st.balloons()

    with col_clear:
        if st.button("Cancel / Discard", use_container_width=True):
            del st.session_state["parsed_receipt"]
            st.rerun()
