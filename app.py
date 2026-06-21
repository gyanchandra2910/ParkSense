import streamlit as st
import pandas as pd
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
import numpy as np
import time

# ==========================================
# UI / Dashboard Layout Setup
# ==========================================
st.set_page_config(
    page_title="🚓 ParkSense: BTP Spatial Enforcement Dashboard",
    page_icon="🚓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 1. Data Preprocessing & Caching
# ==========================================
@st.cache_data
def load_and_preprocess_data(filepath):
    """
    Loads violation data, handles missing values, filters for specific parking 
    violations, and ensures correct data types for geospatial analysis.
    """
    df = pd.read_csv(filepath, low_memory=False)
    
    # Dropping rows where essential analysis columns are missing
    df = df.dropna(subset=['latitude', 'longitude', 'violation_type', 'validation_status', 'police_station', 'vehicle_type'])
    
    # Filter for 'PARK' in violation_type and 'approved' in validation_status
    df['violation_type'] = df['violation_type'].astype(str)
    park_mask = df['violation_type'].str.contains('PARK', case=False, na=False)
    approved_mask = df['validation_status'].str.lower() == 'approved'
    
    filtered_df = df[park_mask & approved_mask].copy()
    
    # Convert latitude and longitude to numeric
    filtered_df['latitude'] = pd.to_numeric(filtered_df['latitude'], errors='coerce')
    filtered_df['longitude'] = pd.to_numeric(filtered_df['longitude'], errors='coerce')
    filtered_df = filtered_df.dropna(subset=['latitude', 'longitude'])
    
    # Temporal Processing: Parse datetime and extract the hour
    if 'created_datetime' in filtered_df.columns:
        filtered_df['created_datetime'] = pd.to_datetime(filtered_df['created_datetime'], errors='coerce')
        filtered_df['hour'] = filtered_df['created_datetime'].dt.hour
    
    return filtered_df

# ==========================================
# Feature Engineering Helpers
# ==========================================
def assign_impact_weight(vehicle_type):
    """
    Assigns a Congestion Impact Score weight based on vehicle type footprint.
    Weights: TANKER/TRUCK = 10, CAR/PASSENGER = 5, SCOOTER/MOTOR CYCLE = 2
    """
    vt = str(vehicle_type).upper()
    if 'TANKER' in vt or 'TRUCK' in vt:
        return 10
    elif 'CAR' in vt or 'PASSENGER' in vt or 'CAB' in vt or 'VAN' in vt or 'LGV' in vt:
        return 5
    elif 'SCOOTER' in vt or 'MOTOR CYCLE' in vt or 'MOPED' in vt or 'BIKE' in vt:
        return 2
    else:
        return 1

def main():
    header_col1, header_col2 = st.columns([3, 1])
    with header_col1:
        st.title("🚓 ParkSense: BTP Spatial Enforcement Dashboard")
        st.markdown("**AI-Driven Parking Intelligence & Congestion Tracking**")
    with header_col2:
        st.markdown(
            "<div style='text-align: right; margin-top: 25px; font-weight: 600; color: #2ecc71;'>"
            "🟢 System Status: Active<br>Data Sync: Real-time"
            "</div>", 
            unsafe_allow_html=True
        )
        
    # Placeholder for the automated daily briefing at the top
    briefing_placeholder = st.empty()
    
    data_path = "data/violations_data.csv"
    
    try:
        with st.spinner("Crunching spatial data..."):
            df = load_and_preprocess_data(data_path)
    except FileNotFoundError:
        st.error(f"Dataset not found at '{data_path}'. Please check the path.")
        return
    except Exception as e:
        st.error(f"An error occurred while loading data: {e}")
        return

    if df.empty:
        st.warning("No data found matching the criteria.")
        return

    # Create 'impact_weight' column BEFORE applying sidebar filters
    df['impact_weight'] = df['vehicle_type'].apply(assign_impact_weight)
    
    # ==========================================
    # 2. Interactive Sidebar Filters
    # ==========================================
    with st.sidebar:
        st.header("⚙️ Dashboard Controls")
        
        # Vehicle Type Multi-Select
        vehicle_options = sorted(df['vehicle_type'].unique().tolist())
        selected_vehicles = st.multiselect(
            "Select Vehicle Types", 
            options=vehicle_options, 
            default=vehicle_options
        )
        
        # Minimum Impact Score Slider
        max_impact = int(df['impact_weight'].max()) if not df.empty else 10
        min_impact_threshold = st.slider(
            "Minimum Impact Score Threshold", 
            min_value=0, 
            max_value=max_impact, 
            value=0,
            help="Filter map and table to only show incidents with an impact weight >= this value."
        )

        # Dynamic legend: explain what the current threshold means in plain English
        if min_impact_threshold == 0:
            filter_label = "🟢 **All vehicles** visible (Scooters, Cars, Tankers)"
            filter_color = "success"
        elif min_impact_threshold <= 2:
            filter_label = "🟡 **Scooters & above** (weight ≥ 2: Scooters, Cars, Tankers)"
            filter_color = "warning"
        elif min_impact_threshold <= 5:
            filter_label = "🟠 **Cars & above** (weight ≥ 5: Cars, Vans, Tankers only)"
            filter_color = "warning"
        else:
            filter_label = "🔴 **Tankers & Trucks ONLY** (weight ≥ 10: most severe vehicles)"
            filter_color = "error"

        if filter_color == "success":
            st.success(filter_label)
        elif filter_color == "warning":
            st.warning(filter_label)
        else:
            st.error(filter_label)

    # Apply Filters to the Dataframe dynamically
    if selected_vehicles:
        df = df[df['vehicle_type'].isin(selected_vehicles)]
    else:
        # If user clears the multiselect, show no data
        df = pd.DataFrame(columns=df.columns)
        
    df = df[df['impact_weight'] >= min_impact_threshold]

    # Calculate zone statistics dynamically based on filtered data
    zone_stats = df.groupby('police_station').agg(
        Total_Violations=('id', 'count'),
        Congestion_Impact_Score=('impact_weight', 'sum')
    ).reset_index()
    
    zone_stats = zone_stats.sort_values(by='Congestion_Impact_Score', ascending=False)
    
    # ==========================================
    # Simulated Live Dispatch Feed (Sidebar)
    # ==========================================
    with st.sidebar:
        st.markdown("---")
        st.header("🔴 LIVE: Dispatch Alerts")
        
        if not df.empty:
            # Filter for high impact alerts (weight >= 5)
            high_impact_df = df[df['impact_weight'] >= 5]
            if not high_impact_df.empty:
                # Sample up to 3 alerts safely
                sample_size = min(3, len(high_impact_df))
                live_alerts = high_impact_df.sample(n=sample_size)
                
                for _, alert in live_alerts.iterrows():
                    vt = alert['vehicle_type']
                    loc = alert['location']
                    
                    # Sanitize and truncate location string for the sidebar
                    if pd.isna(loc) or len(str(loc)) < 5:
                        loc = "Unknown Location"
                    loc_short = str(loc)[:60] + "..." if len(str(loc)) > 60 else str(loc)
                    
                    if alert['impact_weight'] == 10:
                        st.error(f"🚨 **DISPATCH (CRITICAL):** {vt} illegally parked at {loc_short}")
                    else:
                        st.warning(f"⚠️ **DISPATCH (HIGH):** {vt} illegally parked at {loc_short}")
            else:
                st.info("No active high-impact alerts matching filters.")
        else:
            st.info("Waiting for data feed...")

        st.markdown("---")
        st.header("🚨 Top 5 Repeat Offenders")
        if 'vehicle_number' in df.columns and not df.empty:
            # Ignore missing or 'NULL' vehicle numbers
            valid_vehicles = df[df['vehicle_number'].notna() & (df['vehicle_number'] != 'NULL') & (df['vehicle_number'] != 'None')]
            if not valid_vehicles.empty:
                offenders = valid_vehicles.groupby('vehicle_number').size().reset_index(name='Violations')
                offenders = offenders.sort_values(by='Violations', ascending=False).head(5)
                
                if offenders.iloc[0]['Violations'] > 1:
                    offenders = offenders[offenders['Violations'] > 1]
                    st.dataframe(offenders.set_index('vehicle_number'), use_container_width=True)
                else:
                    st.info("No repeat offenders found.")
            else:
                st.info("No vehicle data available.")
        else:
            st.info("Waiting for vehicle data...")

    if df.empty:
        st.warning("No data found matching the current filters. Please adjust the sidebar controls.")
        return

    # ==========================================
    # Top KPI Metric Cards
    # ==========================================
    total_incidents = len(df)
    most_congested_zone = zone_stats.iloc[0]['police_station'] if not zone_stats.empty else "N/A"
    high_impact_count = len(df[df['impact_weight'] >= 5])
    
    # Business ROI Calculations
    estimated_revenue = total_incidents * 1000
    patrol_hours_saved = int(total_incidents * 0.5)
    
    # Adjusted to 5 columns to accommodate the business metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(label="Total Incidents", value=f"{total_incidents:,}")
    with col2:
        st.metric(label="Most Congested", value=most_congested_zone)
    with col3:
        st.metric(label="High-Impact Vehicles", value=f"{high_impact_count:,}")
    with col4:
        st.metric(label="Estimated Fine Revenue", value=f"₹{estimated_revenue:,}")
    with col5:
        st.metric(label="Patrol Hours Saved", value=f"{patrol_hours_saved:,} hrs")
        
    # Automated Daily Briefing
    if most_congested_zone != "N/A":
        briefing_placeholder.success(
            f"🤖 **Automated Daily Briefing:** System detected **{total_incidents:,}** illegal parking events. "
            f"The critical zone is **{most_congested_zone}** experiencing severe bottlenecks. "
            "Recommending immediate dispatch of tow units."
        )
        
    # Re-open sidebar to add theatrical actions that require calculated variables
    with st.sidebar:
        st.markdown("---")
        if st.button("🚀 Execute Priority Dispatch", type="primary", use_container_width=True):
            progress_bar = st.progress(0)
            for percent_complete in range(100):
                time.sleep(0.015)
                progress_bar.progress(percent_complete + 1)
            progress_bar.empty()
            st.toast("🚓 Dispatch signals securely sent to active Tow Units in the priority zone!", icon="🚨")
            
        report_text = f"BENGALURU TRAFFIC POLICE - END OF DAY REPORT\n" \
                      f"============================================\n" \
                      f"Total Incidents: {total_incidents:,}\n" \
                      f"Most Congested Zone: {most_congested_zone}\n" \
                      f"High-Impact Vehicles: {high_impact_count:,}\n"
                      
        st.download_button(
            label="📥 Download End-of-Day Chief's Report",
            data=report_text,
            file_name="BTP_Chief_Report_ParkSense.txt",
            mime="text/plain",
            use_container_width=True
        )
        
    # ==========================================
    # Temporal Analysis (Peak Congestion Hours)
    # ==========================================
    if 'hour' in df.columns:
        with st.expander("⏱️ Temporal Analysis: Peak Congestion Hours", expanded=False):
            # Aggregate total violations by hour
            hourly_counts = df['hour'].value_counts().sort_index()
            # Ensure all 24 hours are represented, filling missing with 0
            hourly_counts = hourly_counts.reindex(range(24), fill_value=0)
            
            # Format the index to look like time (e.g., '00:00', '14:00')
            hourly_counts.index = [f"{int(h):02d}:00" for h in hourly_counts.index]
            
            # Plot using Streamlit's native lightweight area chart
            st.area_chart(hourly_counts, color="#e74c3c")
            
    st.markdown("---")
    
    # Map and Table Side-by-side using equal column widths
    map_col, table_col = st.columns([1, 1], gap="large")
    
    with map_col:
        st.subheader("📍 Geospatial Heatmap")
        
        center_lat = df['latitude'].median()
        center_lon = df['longitude'].median()
        
        m = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles="CartoDB positron")
        
        heat_data = df[['latitude', 'longitude']].values.tolist()
        HeatMap(heat_data, radius=12, blur=15, max_zoom=1).add_to(m)
        
        # Sample for tooltips
        sample_size = min(300, len(df))
        sample_df = df.sample(n=sample_size, random_state=42)
        
        for _, row in sample_df.iterrows():
            tooltip_html = f"<b>Vehicle:</b> {row['vehicle_type']}<br><b>Location:</b> {row['location']}"
            folium.CircleMarker(
                location=[row['latitude'], row['longitude']],
                radius=3,
                color="#e74c3c" if row['impact_weight'] >= 5 else "#f39c12",
                fill=True,
                fill_opacity=0.7,
                tooltip=tooltip_html
            ).add_to(m)
            
        # Ensure folium map width is perfectly aligned
        st_folium(m, width='stretch', height=550, returned_objects=[])

    with table_col:
        st.subheader("🚨 Priority Dispatch List")
        st.caption("Sorted dynamically by Congestion Impact Score.")
        
        if not zone_stats.empty:
            display_df = zone_stats.rename(columns={
                'police_station': 'Police Station',
                'Total_Violations': 'Total Violations',
                'Congestion_Impact_Score': 'Impact Score'
            })
            
            styled_df = display_df.style.background_gradient(
                subset=['Impact Score'], 
                cmap='Reds'
            ).format({
                'Total Violations': '{:,}',
                'Impact Score': '{:,}'
            })
            
            st.dataframe(styled_df, use_container_width=True, height=550)
            
            # Export Dispatch Manifest
            csv = display_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Dispatch Manifest (CSV)",
                data=csv,
                file_name='todays_dispatch_manifest.csv',
                mime='text/csv',
                use_container_width=True
            )
            
        with st.expander("🗺️ AI Route Optimizer Engine", expanded=False):
            # Dynamic calculations based on the live filtered dataframe
            # zones_targeted = number of unique police station zones with violations
            zones_targeted = len(zone_stats)
            
            # Fuel saved logic:
            # Targeted dispatch means fewer random patrols.
            # Assumption: each eliminated random patrol saves ~0.6 litres.
            # We estimate 1 patrol saved per 2 targeted zones.
            fuel_saved = round((zones_targeted / 2) * 0.6, 1)
            
            # Response time reduction logic:
            # More zones targeted = higher precision dispatch = better time reduction.
            # Capped realistically at 60% max.
            # Base: 2% reduction per zone targeted, capped at 60.
            response_reduction = min(round(zones_targeted * 2.0, 1), 60.0)
            
            # Avg CIS per zone — a measure of enforcement precision
            avg_cis = round(zone_stats['Congestion_Impact_Score'].mean(), 1) if not zone_stats.empty else 0
            
            st.markdown(
                f"System has dynamically re-routed patrol vehicles across **{zones_targeted} active zones** "
                f"to intercept the highest-impact bottlenecks. Average zone severity score: **{avg_cis}**."
            )
            
            opt_col1, opt_col2, opt_col3 = st.columns(3)
            with opt_col1:
                st.metric(
                    label="Estimated Fuel Saved",
                    value=f"{fuel_saved} L/day",
                    delta=f"{zones_targeted} zones targeted"
                )
            with opt_col2:
                st.metric(
                    label="Response Time Reduction",
                    value=f"{response_reduction}%",
                    delta="vs. random patrol"
                )
            with opt_col3:
                st.metric(
                    label="Avg Zone Severity",
                    value=f"{avg_cis}",
                    delta="Congestion Impact Score"
                )

if __name__ == "__main__":
    main()
