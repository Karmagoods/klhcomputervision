# Smart Price & Expense Tracker (ZAR)

A private, zero-cost personal finance application built with Streamlit, Google Gemini Flash, Supabase, and OpenStreetMap to **track personal living expenses**, **extract till slips & invoices with AI**, and **find the best grocery deals nearby** in South African Rands (R).

Includes a dedicated **Secondary Vision Lab** preserving experimental computer vision models (Roboflow Bar & Pub AI, DeepFace emotion recognition, and OpenCV motion/face detection).

---

## 🌟 Key Features

1. **📊 Expense Dashboard & Analytics (`pages/1_📊_Dashboard.py`)**
   - Monthly and weekly spending breakdown in Rands (R).
   - Category distribution (Groceries, Dining, Fuel, Utilities, Health, etc.) via Plotly charts.
   - Monthly budget limit tracker with color-coded alerts (green, orange, red).
   - Searchable transaction ledger with line-item inspection and CSV export.

2. **🧾 AI Receipt & Slip Scanner (`pages/2_🧾_Scan_Receipt.py`)**
   - Live photo capture via webcam/phone camera or image upload.
   - Multimodal Gemini Flash extraction: store/vendor, date, VAT 15%, payment method, line items, and unit prices.
   - Interactive review & editor before saving directly to Supabase and high-speed local storage.

3. **🏷️ Product Price Checker (`pages/3_🏷️_Price_Checker.py`)**
   - Barcode (EAN/UPC) and text search.
   - Integrates with Open Food Facts API (100% free open database) for product metadata and Nutri-Scores.
   - Personal price memory: compares current prices with past prices logged from your own receipts.
   - Baseline South African supermarket benchmarks (Checkers, Pick n Pay, Woolworths, Spar, Shoprite).

4. **📍 Find Best Price Nearby (`pages/4_📍_Best_Price_Nearby.py`)**
   - Store discovery via OpenStreetMap Overpass API (Free, zero cost).
   - Interactive map with store pins and distance calculations in km.
   - **Basket Price Optimizer**: Select a list of items; calculates total basket cost across nearby chains to find the cheapest supermarket.

5. **🧪 Secondary Computer Vision Lab (`pages/5_🧪_Vision_Lab.py`)**
   - Houses the experimental research tools:
     - Gemini Flash Bar & Pub AI (Roboflow Workflow)
     - DeepFace Emotion Recognition
     - Packaging & Product Label OCR
     - OpenCV Face and Motion Detection

---

## 💸 Cost Architecture (100% Free Tiers)

- **Gemini Flash**: Free rate limit tier via Google AI Studio.
- **Supabase**: Free tier (500 MB database, auth, REST API).
- **OpenStreetMap**: 100% free open data (Overpass API / Nominatim) for store geolocation.
- **Open Food Facts**: 100% free open API for product barcodes and nutrition.
- **Streamlit**: 100% free open-source framework.

---

## 🚀 Running the App

Activate your virtual environment and launch Streamlit:

```powershell
.\venv311\Scripts\activate
streamlit run app.py
```

### Configuration (`.streamlit/secrets.toml` or `.env`)

```toml
GOOGLE_API_KEY = "your-google-gemini-api-key"
SUPABASE_URL = "https://<your-project-ref>.supabase.co"
SUPABASE_KEY = "your-supabase-anon-or-service-key"
```
