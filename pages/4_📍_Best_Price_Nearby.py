import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
import plotly.express as px

from services.geo_service import (
    find_nearby_stores_osm,
    DEFAULT_CITIES
)
from services.price_service import SA_GROCERY_BENCHMARKS
from services.expense_service import is_supabase_ready

st.set_page_config(
    page_title="Find Best Price Nearby | Price & Expense Tracker",
    page_icon="📍",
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

st.title("📍 Find Best Price Nearby")
st.caption("Locate grocery stores in your area and find where your shopping basket costs the least.")

# -----------------------------------------------------------------------------
# Location Controls
# -----------------------------------------------------------------------------
c_city, c_radius = st.columns([2, 1])

with c_city:
    city_choice = st.selectbox("Select Area in South Africa", list(DEFAULT_CITIES.keys()) + ["Custom GPS Coordinates..."])
    if city_choice == "Custom GPS Coordinates...":
        c_lat, c_lon = st.columns(2)
        with c_lat:
            user_lat = st.number_input("Latitude", value=-26.1076, format="%.5f")
        with c_lon:
            user_lon = st.number_input("Longitude", value=28.0567, format="%.5f")
    else:
        user_lat, user_lon = DEFAULT_CITIES[city_choice]

with c_radius:
    radius_km = st.slider("Search Radius (km)", min_value=1.0, max_value=15.0, value=5.0, step=0.5)

# Fetch stores
with st.spinner("Finding nearby stores via OpenStreetMap..."):
    nearby_stores = find_nearby_stores_osm(user_lat, user_lon, radius_km=radius_km)

st.write(f"Found **{len(nearby_stores)} stores** within **{radius_km} km** of your location.")

# -----------------------------------------------------------------------------
# Interactive Map & Store List
# -----------------------------------------------------------------------------
col_map, col_list = st.columns([1.5, 1])

with col_map:
    st.subheader("🗺️ Store Map")
    # Initialize Folium Map
    m = folium.Map(location=[user_lat, user_lon], zoom_start=13, tiles="CartoDB positron")

    # User location marker
    folium.Marker(
        [user_lat, user_lon],
        popup="📍 Your Location",
        tooltip="You are here",
        icon=folium.Icon(color="red", icon="user", prefix="fa")
    ).add_to(m)

    # Store markers
    chain_colors = {
        "Checkers": "teal",
        "Pick n Pay": "blue",
        "Woolworths": "black",
        "Spar": "green",
        "Shoprite": "red",
        "Dis-Chem": "purple",
        "Clicks": "orange"
    }

    for s in nearby_stores:
        color = chain_colors.get(s["chain"], "gray")
        folium.Marker(
            [s["latitude"], s["longitude"]],
            popup=f"<b>{s['name']}</b><br>Chain: {s['chain']}<br>Distance: {s['distance_km']} km",
            tooltip=f"{s['name']} ({s['distance_km']} km)",
            icon=folium.Icon(color=color, icon="shopping-cart", prefix="fa")
        ).add_to(m)

    st_folium(m, width="100%", height=450)

with col_list:
    st.subheader("🏬 Nearby Stores")
    if nearby_stores:
        df_stores = pd.DataFrame(nearby_stores)
        df_show = df_stores[["name", "chain", "distance_km", "address"]].copy()
        df_show.rename(columns={
            "name": "Store Name",
            "chain": "Chain",
            "distance_km": "Distance (km)",
            "address": "Address / Area"
        }, inplace=True)
        st.dataframe(df_show, use_container_width=True, height=450)
    else:
        st.info("No stores detected within this radius. Try expanding the search radius.")

# -----------------------------------------------------------------------------
# Shopping Basket Optimizer
# -----------------------------------------------------------------------------
st.divider()
st.header("🧺 Shopping Basket Price Optimizer")
st.caption("Select items you plan to buy. We compute the total basket cost across nearby supermarket chains.")

items_available = list(SA_GROCERY_BENCHMARKS.keys())
selected_items = st.multiselect(
    "Select Items for your Shopping Basket",
    options=items_available,
    default=["fresh milk 2l", "white bread 700g", "eggs large 18pk", "sunflower oil 2l"]
)

if selected_items:
    # Compute basket cost per chain
    chains = ["Checkers", "Pick n Pay", "Woolworths", "Spar", "Shoprite"]
    basket_costs = {c: 0.0 for c in chains}

    for item_key in selected_items:
        prices = SA_GROCERY_BENCHMARKS[item_key]
        for c in chains:
            basket_costs[c] += prices.get(c, 0.0)

    sorted_baskets = sorted(basket_costs.items(), key=lambda x: x[1])
    cheapest_chain, lowest_total = sorted_baskets[0]
    priciest_chain, highest_total = sorted_baskets[-1]
    potential_savings = highest_total - lowest_total

    b1, b2, b3 = st.columns(3)
    b1.metric("Lowest Basket Price", f"R {lowest_total:,.2f}", f"at {cheapest_chain}")
    b2.metric("Highest Basket Price", f"R {highest_total:,.2f}", f"at {priciest_chain}", delta_color="inverse")
    b3.metric("Potential Savings", f"R {potential_savings:,.2f}", f"Save {(potential_savings / highest_total * 100):.1f}%")

    # Basket comparison chart
    df_basket = pd.DataFrame([{"Supermarket Chain": c, "Total Basket Cost (R)": amt} for c, amt in sorted_baskets])
    fig_basket = px.bar(
        df_basket,
        x="Supermarket Chain",
        y="Total Basket Cost (R)",
        color="Supermarket Chain",
        text="Total Basket Cost (R)",
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_basket.update_traces(texttemplate='R %{text:,.2f}', textposition='outside')
    fig_basket.update_layout(showlegend=False, yaxis_title="Total Basket (R)", margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(fig_basket, use_container_width=True)

    # Find closest branch of cheapest chain
    matching_stores = [s for s in nearby_stores if s["chain"] == cheapest_chain]
    if matching_stores:
        closest = matching_stores[0]
        st.success(f"💡 **Recommendation**: Visit **{closest['name']}** located **{closest['distance_km']} km away** ({closest['address']}) for your best basket price of **R {lowest_total:,.2f}**.")
    else:
        st.info(f"💡 **Recommendation**: {cheapest_chain} offers the best basket price of R {lowest_total:,.2f} for these items.")
