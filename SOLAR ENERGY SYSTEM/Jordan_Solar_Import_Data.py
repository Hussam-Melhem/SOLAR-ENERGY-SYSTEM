import requests
import pandas as pd
from datetime import datetime

# ==============================
# List of Jordanian governorates with approximate coordinates
# ==============================
governorates = {
    "Amman": (31.9634, 35.9304),
    "Irbid": (32.5566, 35.8495),
    "Zarqa": (32.0728, 36.0886),
    "Aqaba": (29.5261, 35.0078),
    "Madaba": (31.7166, 35.7935),
    "Mafraq": (32.3420, 36.2127),
    "Karak": (31.1855, 35.7041),
    "Jerash": (32.2761, 35.8916),
    "Ajloun": (32.3333, 35.7519),
    "Tafilah": (30.8378, 35.6111),
    "Ma'an": (30.1948, 35.7345),
    "Balqa": (32.0175, 35.7605)
}

start_date = "2023-01-01"
end_date = "2025-10-19"  

all_data = []

# ==============================
# Collect data for each governorate
# ==============================
for gov, (lat, lon) in governorates.items():
    print(f" Processing: {gov}")
    url = (
        f"https://power.larc.nasa.gov/api/temporal/hourly/point?"
        f"parameters=ALLSKY_SFC_SW_DWN,T2M,WS10M,RH2M,PRECTOTCORR,ALLSKY_SFC_PAR_TOT&"
        f"community=RE&longitude={lon}&latitude={lat}&"
        f"start={start_date.replace('-', '')}&end={end_date.replace('-', '')}&format=JSON"
    )
    
    response = requests.get(url)
    data = response.json()
    
    for time, ghi in data['properties']['parameter']['ALLSKY_SFC_SW_DWN'].items():
        dni = data['properties']['parameter']['ALLSKY_SFC_PAR_TOT'][time]  
        dhi = ghi - dni  
        temp = data['properties']['parameter']['T2M'][time]
        wind = data['properties']['parameter']['WS10M'][time]
        humidity = data['properties']['parameter']['RH2M'][time]
        pressure = data['properties']['parameter']['PRECTOTCORR'][time]
        
        dt = datetime.strptime(time, "%Y%m%d%H")
        all_data.append({
            "Governorate": gov,
            "GHI": ghi,
            "DNI": dni,
            "DHI": dhi,
            "Temperature": temp,
            "Wind_Speed": wind,
            "Humidity": humidity,
            "Pressure": pressure,
            "Hour": dt.hour,
            "Day_of_Week": dt.weekday(),
            "Month": dt.month,
            "Solar_Power": ghi * 0.18  
        })

# ==============================
# Convert list to DataFrame and save as CSV
# ==============================
df = pd.DataFrame(all_data)
df.to_csv("Jordan_Solar_All_Governorates_Until_2025-10-19.csv", index=False)
print(" File 'Jordan_Solar_All_Governorates_Until_2025-10-19.csv' created successfully")
