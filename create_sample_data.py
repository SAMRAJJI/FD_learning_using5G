import pandas as pd
import numpy as np

# Create synthetic traffic data
np.random.seed(42)

# Parameters
num_nodes = 10  # 10 traffic sensors/locations
num_timestamps = 1000  # 1000 time points

data = []

for t in range(num_timestamps):
    for node in range(num_nodes):
        # Simulate traffic patterns
        hour = (t % 288) / 12  # 24 hours (5-min intervals)
        
        # Morning and evening rush hours
        rush_multiplier = 1 + 0.5 * np.sin(hour * np.pi / 12)
        
        speed = 30 + 20 * rush_multiplier + np.random.randn() * 5
        flow = 100 + 50 * rush_multiplier + np.random.randn() * 10
        occupancy = 0.3 + 0.2 * rush_multiplier + np.random.randn() * 0.05
        
        # Ensure values are realistic
        speed = max(10, min(80, speed))
        flow = max(0, flow)
        occupancy = max(0, min(1, occupancy))
        
        data.append({
            'timestamp': t,
            'node_id': node,
            'speed': speed,
            'flow': flow,
            'occupancy': occupancy
        })

# Create DataFrame
df = pd.DataFrame(data)

# Save to CSV
df.to_csv('data/sumo_traffic.csv', index=False)

print("✅ Sample SUMO dataset created!")
print(f"   Location: data/sumo_traffic.csv")
print(f"   Shape: {len(df)} rows")
print(f"   Nodes: {num_nodes}")
print(f"   Timestamps: {num_timestamps}")
print("\nFirst few rows:")
print(df.head(10))