"""
MetaSploit dataset conversion script (all synthetic TLS flows are malicious)

The script converts each CSV row into a flow made of a packet list.
Output:
- ms_flows.pkl: all processed flows with metadata
"""

import os

import pandas as pd
import numpy as np
import pickle
from pathlib import Path

# Parameters
MAX_PACKETS = 20  # The dataset has up to 20 packets per flow
LAYER = 'tls'  # Use the TLS layer (or 'ip' to use the IP layer)

# Paths
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, '..', 'RawData', 'ms', 'ms-full.csv')
output_flows = os.path.join(script_dir, '..', 'Data', 'ms', 'ms_flows.pkl')

# Convert a CSV row into a flow
# Args:
#   row (pd.Series): DataFrame row
#   layer (str): 'tls' or 'ip' - layer to use for features
# Returns:
#   list: Flow represented as a list of dictionaries (packets)
def convert_csv_row_to_flow(row, layer='tls'):
    flow = []
    start_time = row['start_time']
    cumulative_time = 0.0
    
    for i in range(MAX_PACKETS):
        # Extract the i-th packet features
        length_col = f'{layer}_b_{i}'
        ipt_col = f'{layer}_ipt_{i}'
        dir_col = f'{layer}_dir_{i}'
        
        # Check whether the packet exists (value != -1)
        if length_col not in row or row[length_col] == -1:
            break
            
        length = row[length_col]
        ipt = row[ipt_col] if row[ipt_col] != -1 else 0.0
        raw_dir = row[dir_col]
        # Direction mapping: the CSV uses 0=forward, 1=reverse (0 is the direction of the
        # packet that initiates the connection, i.e. client->server; 1 is the opposite, server->client)
        # Align to the {-1, 1} convention used by the other datasets (PCAP-based)
        # -1 in the CSV is the "missing packet" sentinel, handled by the break on length == -1
        if raw_dir == 0:
            direction = 1  # forward (client -> server)
        elif raw_dir == 1:
            direction = -1   # reverse (server -> client)
        else:
            direction = 0   # fallback (should not happen)
        
        # Compute absolute timestamp
        timestamp = start_time + cumulative_time
        
        # Build the packet dictionary
        # Note: tls_ipt in the CSV is in milliseconds -> convert to seconds to align with the PCAP-based datasets whose IAT is computed from Scapy timestamps
        packet = {
            'timestamp': timestamp,
            'length': int(length),
            'direction': int(direction),
            'iat': float(ipt) / 1000.0
        }
        
        flow.append(packet)
        
        # Update cumulative time for the next packet
        cumulative_time += ipt
    
    return flow

# Load and convert the dataset
# Args:
#   csv_path (str): Path to the CSV file
#   layer (str): 'tls' or 'ip' - layer to use for features
#   max_rows (int): Maximum number of rows to process (None = all)
# Returns:
#   list: List of converted flows
def load_and_convert_ms_dataset(csv_path, layer='tls', max_rows=None):
    print(f"Loading dataset from {csv_path}")
    
    # Load CSV (chunking if needed)
    if max_rows:
        df = pd.read_csv(csv_path, nrows=max_rows)
    else:
        df = pd.read_csv(csv_path)
    
    print(f"Dataset loaded: {len(df)} rows")
    print(f"Converting to compatible format using layer '{layer}'")
    
    flows = []
    skipped = 0
    
    for idx, row in df.iterrows():
        if idx % 10000 == 0:
            print(f"Processed {idx}/{len(df)} rows")
        
        flow = convert_csv_row_to_flow(row, layer=layer)
        
        # Filter out empty or too-short flows
        if len(flow) < 3:
            skipped += 1
            continue
            
        flows.append(flow)
    
    print(f"Conversion completed: {len(flows)} valid flows, {skipped} discarded flows")
    return flows

# Save the flows as a pickle file
def save_flows(flows, output_path):
    print(f"Saving to {output_path}")
    # Create the output directory if it does not exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    data = {
        'all_flows': flows,
        'labels': [1] * len(flows),  # All malicious
        'metadata': {
            'source': 'MetaSploit',
            'attack_type': 'Known Attack - C2 traffic',
            'total_flows': len(flows),
            'note': 'All flows are malicious'
        }
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved {len(flows)} flows")

# Load flows from a pickle file
def load_flows(pickle_path):
    print(f"Loading flows from {pickle_path}")
    with open(pickle_path, 'rb') as f:
        data = pickle.load(f)
    if isinstance(data, dict) and 'all_flows' in data:
        flows = data['all_flows']
    else:
        flows = data  # Backward compatibility with the old format
    print(f"Loaded {len(flows)} flows")
    return flows

# Function to print flow statistics
def print_flow_statistics(flows, name="Dataset"):
    if not flows:
        print(f"{name}: No flows")
        return
    
    lengths = [len(flow) for flow in flows]
    packet_lengths = []
    iats = []
    
    for flow in flows:
        for pkt in flow:
            packet_lengths.append(pkt['length'])
            iats.append(pkt['iat'])
    
    print(f"\n{name} - Statistics:")
    print(f"  Number of flows: {len(flows)}")
    print(f"  Packets per flow - min: {min(lengths)}, max: {max(lengths)}, mean: {np.mean(lengths):.2f}")
    print(f"  Packet length - min: {min(packet_lengths)}, max: {max(packet_lengths)}, mean: {np.mean(packet_lengths):.2f}")
    print(f"  IAT - min: {min(iats):.6f}, max: {max(iats):.6f}, mean: {np.mean(iats):.6f}")

# Main
if __name__ == "__main__":
    
    # Check that the file exists
    if not Path(csv_path).is_file():
        print(f"Error: file {csv_path} not found!")
        exit(1)
    
    # Load all available flows; the 4:1 ratio is handled in the training script
    MAX_ROWS = None  # No limit: load all available malicious flows
    
    print("="*60)
    print("MS DATASET CONVERSION")
    print("="*60)
    
    # 1. Load and convert the dataset
    flows = load_and_convert_ms_dataset(csv_path, layer=LAYER, max_rows=MAX_ROWS)
    
    # 2. Statistics
    print_flow_statistics(flows, name="Full Dataset")
    
    # 3. Save flows (all flows, without splitting)
    save_flows(flows, output_flows)
    
    print("\n" + "="*60)
    print("CONVERSION COMPLETED!")
    print("="*60)
    print(f"\nGenerated file:")
    print(f"  {output_flows} - All flows ({len(flows)} malicious)")
