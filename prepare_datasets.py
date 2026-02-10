"""
FIXED: Prepare real datasets for federated learning experiments
"""

import numpy as np
import pandas as pd
import h5py
import os
from pathlib import Path


def prepare_metr_la(h5_path, output_dir='./data/processed'):
    """
    FIXED: Prepare METR-LA dataset
    """
    print("\n" + "="*60)
    print("📊 Preparing METR-LA Dataset")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(h5_path):
        print(f"❌ File not found: {h5_path}")
        return False
    
    try:
        with h5py.File(h5_path, 'r') as f:
            print(f"\n📂 Keys in HDF5 file: {list(f.keys())}")
            
            # METR-LA typically has 'df' key
            if 'df' in f.keys():
                # 'df' is a group, we need to get the actual data
                df_group = f['df']
                
                # Check what's inside the 'df' group
                if hasattr(df_group, 'keys'):
                    print(f"   Contents of 'df': {list(df_group.keys())}")
                    
                    # Common structure: df/block0_values or df/axis0, df/axis1
                    if 'block0_values' in df_group.keys():
                        data = df_group['block0_values'][:]
                    elif 'values' in df_group.keys():
                        data = df_group['values'][:]
                    else:
                        # Try to get first available dataset
                        first_key = list(df_group.keys())[0]
                        data = df_group[first_key][:]
                else:
                    # If df is directly a dataset
                    data = df_group[:]
            else:
                # Use first available key
                first_key = list(f.keys())[0]
                data = f[first_key][:]
            
            print(f"\n📊 Data shape: {data.shape}")
            print(f"   Data type: {data.dtype}")
            
            # If data is 2D (samples, nodes), add feature dimension
            if len(data.shape) == 2:
                print("   Converting 2D to 3D by adding feature dimension...")
                data = np.expand_dims(data, axis=-1)
                print(f"   New shape: {data.shape}")
            
            # Handle transposition if needed
            # Expected: (num_samples, num_nodes, num_features)
            if data.shape[0] < data.shape[1]:
                print(f"   Transposing data (seems like nodes are first dimension)...")
                data = np.transpose(data, (1, 0, 2) if len(data.shape) == 3 else (1, 0))
                if len(data.shape) == 2:
                    data = np.expand_dims(data, axis=-1)
                print(f"   New shape after transpose: {data.shape}")
            
            # Replace NaN values with 0
            if np.isnan(data).any():
                print(f"   Found {np.isnan(data).sum()} NaN values, replacing with 0...")
                data = np.nan_to_num(data, nan=0.0)
            
            # Split into train/val/test (70/15/15)
            num_samples = data.shape[0]
            train_size = int(0.7 * num_samples)
            val_size = int(0.15 * num_samples)
            
            train_data = data[:train_size]
            val_data = data[train_size:train_size + val_size]
            test_data = data[train_size + val_size:]
            
            # Save processed data
            output_path = os.path.join(output_dir, 'metr_la_processed.h5')
            with h5py.File(output_path, 'w') as out_f:
                out_f.create_dataset('train', data=train_data, compression='gzip')
                out_f.create_dataset('val', data=val_data, compression='gzip')
                out_f.create_dataset('test', data=test_data, compression='gzip')
            
            print(f"\n✅ METR-LA processed successfully!")
            print(f"   Train: {train_data.shape}")
            print(f"   Val: {val_data.shape}")
            print(f"   Test: {test_data.shape}")
            print(f"   Num nodes: {train_data.shape[1]}")
            print(f"   Num features: {train_data.shape[2]}")
            print(f"   Saved to: {output_path}")
            
            return True
            
    except Exception as e:
        print(f"❌ Error processing METR-LA: {e}")
        import traceback
        traceback.print_exc()
        return False


def prepare_pems_bay(h5_path, output_dir='./data/processed'):
    """
    FIXED: Prepare PEMS-BAY dataset - handle nested groups
    """
    print("\n" + "="*60)
    print("📊 Preparing PEMS-BAY Dataset")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(h5_path):
        print(f"❌ File not found: {h5_path}")
        return False
    
    try:
        with h5py.File(h5_path, 'r') as f:
            print(f"\n📂 Keys in HDF5 file: {list(f.keys())}")
            
            # PEMS-BAY has 'speed' as a group, not dataset
            if 'speed' in f.keys():
                speed_group = f['speed']
                
                # Check if it's a group or dataset
                if isinstance(speed_group, h5py.Group):
                    print(f"   'speed' is a group, contents: {list(speed_group.keys())}")
                    
                    # Common structure: speed/block0_values or similar
                    if 'block0_values' in speed_group.keys():
                        data = speed_group['block0_values'][:]
                        print(f"✅ Found data under: speed/block0_values")
                    elif 'values' in speed_group.keys():
                        data = speed_group['values'][:]
                        print(f"✅ Found data under: speed/values")
                    elif 'axis0' in speed_group.keys() and 'block0_values' in speed_group.keys():
                        # Similar to METR-LA structure
                        data = speed_group['block0_values'][:]
                        print(f"✅ Found data under: speed/block0_values")
                    else:
                        # Get first available dataset in the group
                        first_key = list(speed_group.keys())[0]
                        data = speed_group[first_key][:]
                        print(f"✅ Using data from: speed/{first_key}")
                else:
                    # If it's directly a dataset
                    data = speed_group[:]
                    print(f"✅ Found data under key: 'speed'")
            else:
                # Use first available key
                first_key = list(f.keys())[0]
                item = f[first_key]
                
                if isinstance(item, h5py.Group):
                    # It's a group, try to get data from it
                    sub_keys = list(item.keys())
                    print(f"   '{first_key}' is a group with: {sub_keys}")
                    data = item[sub_keys[0]][:]
                else:
                    data = item[:]
                print(f"ℹ️ Using data from key: '{first_key}'")
            
            print(f"\n📊 Data shape: {data.shape}")
            print(f"   Data type: {data.dtype}")
            
            # If data is 2D, add feature dimension
            if len(data.shape) == 2:
                print("   Converting 2D to 3D by adding feature dimension...")
                data = np.expand_dims(data, axis=-1)
                print(f"   New shape: {data.shape}")
            
            # Handle transposition if needed
            if data.shape[0] < data.shape[1]:
                print(f"   Transposing data...")
                data = np.transpose(data, (1, 0, 2) if len(data.shape) == 3 else (1, 0))
                if len(data.shape) == 2:
                    data = np.expand_dims(data, axis=-1)
                print(f"   New shape after transpose: {data.shape}")
            
            # Replace NaN values
            if np.isnan(data).any():
                num_nans = np.isnan(data).sum()
                print(f"   Found {num_nans} NaN values, replacing with 0...")
                data = np.nan_to_num(data, nan=0.0)
            
            # Split into train/val/test
            num_samples = data.shape[0]
            train_size = int(0.7 * num_samples)
            val_size = int(0.15 * num_samples)
            
            train_data = data[:train_size]
            val_data = data[train_size:train_size + val_size]
            test_data = data[train_size + val_size:]
            
            # Save processed data
            output_path = os.path.join(output_dir, 'pems_bay_processed.h5')
            with h5py.File(output_path, 'w') as out_f:
                out_f.create_dataset('train', data=train_data, compression='gzip')
                out_f.create_dataset('val', data=val_data, compression='gzip')
                out_f.create_dataset('test', data=test_data, compression='gzip')
            
            print(f"\n✅ PEMS-BAY processed successfully!")
            print(f"   Train: {train_data.shape}")
            print(f"   Val: {val_data.shape}")
            print(f"   Test: {test_data.shape}")
            print(f"   Num nodes: {train_data.shape[1]}")
            print(f"   Num features: {train_data.shape[2]}")
            print(f"   Saved to: {output_path}")
            
            return True
            
    except Exception as e:
        print(f"❌ Error processing PEMS-BAY: {e}")
        import traceback
        traceback.print_exc()
        return False


def prepare_sumo(sumo_base_dir, output_dir='./data/processed'):
    """
    FIXED: Prepare SUMO dataset - create timestamp from Step column
    """
    print("\n" + "="*60)
    print("📊 Preparing SUMO Dataset")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all CSV files
    csv_files = []
    for root, dirs, files in os.walk(sumo_base_dir):
        for file in files:
            if file.endswith('.csv'):
                csv_files.append(os.path.join(root, file))
    
    if len(csv_files) == 0:
        print(f"❌ No CSV files found in {sumo_base_dir}")
        return False
    
    print(f"\n📂 Found {len(csv_files)} CSV files")
    
    # Read and combine CSV files
    all_dfs = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            all_dfs.append(df)
            print(f"✅ Loaded: {os.path.basename(csv_file)} ({len(df)} rows)")
        except Exception as e:
            print(f"⚠️ Could not load {csv_file}: {e}")
    
    if len(all_dfs) == 0:
        print("❌ No CSV files could be loaded")
        return False
    
    # Combine all dataframes
    combined_df = pd.concat(all_dfs, ignore_index=True)
    print(f"\n📊 Combined dataset: {len(combined_df)} rows")
    print(f"   Columns: {list(combined_df.columns)}")
    
    # YOUR DATA HAS: VehicleID, Step, Speed, and other features
    # We need: timestamp, node_id, speed (and other features)
    
    # Use Step as timestamp, VehicleID as node_id
    print("\n🔧 Processing SUMO data...")
    
    # Select relevant columns
    # Based on your data: Step, VehicleID, Speed, Acceleration, gap, etc.
    feature_columns = ['Speed', 'Acceleration', 'gap']
    
    # Check which feature columns actually exist
    available_features = [col for col in feature_columns if col in combined_df.columns]
    
    if 'Speed' not in combined_df.columns:
        print("❌ Speed column not found!")
        return False
    
    print(f"   Using features: {available_features}")
    
    # Create processed dataframe
    processed_df = pd.DataFrame()
    processed_df['timestamp'] = combined_df['Step']
    processed_df['node_id'] = combined_df['VehicleID']
    
    for feature in available_features:
        processed_df[feature] = combined_df[feature]
    
    # Remove rows with NaN in critical columns
    processed_df = processed_df.dropna(subset=['timestamp', 'node_id', 'Speed'])
    
    # Sort by timestamp and node_id
    processed_df = processed_df.sort_values(['timestamp', 'node_id'])
    
    print(f"\n📊 Processed SUMO data:")
    print(f"   Total rows: {len(processed_df)}")
    print(f"   Unique timestamps: {processed_df['timestamp'].nunique()}")
    print(f"   Unique vehicles: {processed_df['node_id'].nunique()}")
    print(f"   Features: {available_features}")
    
    # Save processed data
    output_path = os.path.join(output_dir, 'sumo_processed.csv')
    processed_df.to_csv(output_path, index=False)
    
    print(f"\n✅ SUMO processed successfully!")
    print(f"   Saved to: {output_path}")
    print(f"\n📋 Sample of processed data:")
    print(processed_df.head(10))
    
    return True


def main():
    """Main preparation function"""
    
    print("\n" + "="*60)
    print("🚀 DATASET PREPARATION FOR FEDERATED LEARNING")
    print("="*60)
    
    # CHANGE THESE PATHS TO MATCH YOUR DATASET LOCATIONS
    METR_LA_PATH = "./data/metr-la/metr-la.h5"
    PEMS_BAY_PATH = "./data/pems-bay/pems-bay.h5"
    SUMO_BASE_DIR = "./data/SUMO"
    
    print(f"\n⚙️ Configuration:")
    print(f"   METR-LA: {METR_LA_PATH}")
    print(f"   PEMS-BAY: {PEMS_BAY_PATH}")
    print(f"   SUMO: {SUMO_BASE_DIR}")
    print()
    
    results = {}
    
    # Prepare METR-LA
    if os.path.exists(METR_LA_PATH):
        results['metr-la'] = prepare_metr_la(METR_LA_PATH)
    else:
        print(f"\n⚠️ METR-LA file not found: {METR_LA_PATH}")
        results['metr-la'] = False
    
    # Prepare PEMS-BAY
    if os.path.exists(PEMS_BAY_PATH):
        results['pems-bay'] = prepare_pems_bay(PEMS_BAY_PATH)
    else:
        print(f"\n⚠️ PEMS-BAY file not found: {PEMS_BAY_PATH}")
        results['pems-bay'] = False
    
    # Prepare SUMO
    if os.path.exists(SUMO_BASE_DIR):
        results['sumo'] = prepare_sumo(SUMO_BASE_DIR)
    else:
        print(f"\n⚠️ SUMO directory not found: {SUMO_BASE_DIR}")
        results['sumo'] = False
    
    # Summary
    print("\n" + "="*60)
    print("📊 PREPARATION SUMMARY")
    print("="*60)
    
    for dataset, success in results.items():
        status = "✅ Success" if success else "❌ Failed"
        print(f"   {dataset.upper()}: {status}")
    
    print("\n💾 Processed files location: ./data/processed/")
    
    if results['metr-la']:
        print("   ✅ metr_la_processed.h5")
    if results['pems-bay']:
        print("   ✅ pems_bay_processed.h5")
    if results['sumo']:
        print("   ✅ sumo_processed.csv")
    
    print()


if __name__ == '__main__':
    main()