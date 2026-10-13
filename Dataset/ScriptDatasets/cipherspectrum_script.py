import pyshark
import pickle
import os
import re


def find_pcap_files_recursive(input_folder):
    """Find all .pcap files in a folder and its subfolders."""
    found_files = []

    for root, _, files in os.walk(input_folder):
        for file_name in files:
            if file_name.lower().endswith('.pcap'):
                found_files.append(os.path.join(root, file_name))

    # Stable sort for reproducible output
    found_files.sort()
    return found_files


def is_client_hello(pkt):
    """Detect whether the TLS packet contains a ClientHello handshake (type=1)."""
    if not hasattr(pkt, 'tls') or not hasattr(pkt.tls, 'handshake_type'):
        return False

    handshake_type_raw = str(pkt.tls.handshake_type)
    handshake_types = re.findall(r'\d+', handshake_type_raw)
    return '1' in handshake_types

def extract_flows_from_single_pcap(pcap_path):
    """Process a single PCAP file and return a list of its flows."""
    # Use the tls.record filter to ignore pure TCP fragments and keep only TLS data
    cap = pyshark.FileCapture(pcap_path, display_filter='tls.record', keep_packets=False)

    flows = {}

    for pkt in cap:
        try:
            if 'TCP' in pkt:
                transport_layer = pkt.tcp
            elif 'UDP' in pkt:
                transport_layer = pkt.udp
            else:
                continue

            # Ignore pure TCP fragments hidden by the GUI
            if not hasattr(pkt, 'tls') or not hasattr(pkt.tls, 'record_version'):
                continue

            ip_src = pkt.ip.src
            ip_dst = pkt.ip.dst
            port_src = transport_layer.srcport
            port_dst = transport_layer.dstport

        except AttributeError:
            continue

        forward_key = f"{ip_src}:{port_src}-{ip_dst}:{port_dst}"
        reverse_key = f"{ip_dst}:{port_dst}-{ip_src}:{port_src}"

        # Map direction to numeric format
        if forward_key in flows:
            flow_key = forward_key
            direction = 1  # Same direction as the initial packet
        elif reverse_key in flows:
            flow_key = reverse_key
            direction = -1 # Opposite direction to the initial packet
        else:
            # Start a new flow only if the first observed packet is ClientHello
            if not is_client_hello(pkt):
                continue

            flow_key = forward_key
            direction = 1  # Client -> Server (direction anchored to the ClientHello)
            flows[flow_key] = {
                'features': [],
                'last_time': float(pkt.sniff_timestamp)
            }

        # Maximum of 20 packets per flow
        if len(flows[flow_key]['features']) >= 20:
            continue

        current_time = float(pkt.sniff_timestamp)

        if len(flows[flow_key]['features']) == 0:
            iat = 0.0
        else:
            iat = current_time - flows[flow_key]['last_time']

        size = int(pkt.length)

        flows[flow_key]['features'].append({
            'length': size,
            'direction': direction,
            'iat': round(iat, 6)
        })

        flows[flow_key]['last_time'] = current_time

    cap.close()

    # Return only the feature list, without the IP:Port keys
    flows_list = [data['features'] for data in flows.values()]
    return flows_list


def extract_features_folder_for_ml(input_folder, output_pkl):
    """Recursively search all PCAPs, process them, and save them into a single PKL."""
    print(f"Starting folder exploration: {input_folder}")

    # Find all .pcap and .pcapng files, including subfolders
    files_to_process = find_pcap_files_recursive(input_folder)

    if not files_to_process:
        print("Error: no .pcap file found in the specified folder.")
        return

    print(f"Found {len(files_to_process)} files to process. Starting extraction\n")

    all_anonymized_flows = []

    # Iterate over each file found in the folder
    for i, pcap_file in enumerate(files_to_process, start=1):
        file_name = os.path.basename(pcap_file)
        print(f"[{i}/{len(files_to_process)}] Processing: {file_name}")

        # Extract flows
        extracted_flows = extract_flows_from_single_pcap(pcap_file)

        # Add this file's flows to the global list
        all_anonymized_flows.extend(extracted_flows)
        print(f"    -> Extracted {len(extracted_flows)} flows from {file_name}")

    # Save everything under the 'benign_flows' key
    data_to_save = {
        'benign_flows': all_anonymized_flows
    }

    with open(output_pkl, 'wb') as f:
        pickle.dump(data_to_save, f)

    print(f"\n======================================")
    print(f"Extraction completed successfully")
    print(f"Total flows extracted and merged: {len(all_anonymized_flows)}")
    print(f"Aggregated file saved to: {output_pkl}")


def process_algorithm_folders(base_data_dir, output_dir=None):
    """Generate an aggregated PKL for each requested TLS algorithm folder."""
    target_folders = ['aes-128-gcm', 'aes-256-gcm', 'chacha20-poly1305']

    if output_dir is None:
        output_dir = base_data_dir

    os.makedirs(output_dir, exist_ok=True)

    for folder_name in target_folders:
        output_pkl = os.path.join(output_dir, f"{folder_name}_flows.pkl")
        print(f"\nProcessing algorithm folder: {folder_name}")
        extract_features_folder_for_ml(os.path.join(base_data_dir, folder_name), output_pkl)


# --- EXECUTION ---
script_dir = os.path.dirname(os.path.abspath(__file__))
base_data_dir = os.path.abspath(os.path.join(script_dir, '..', 'RawData', 'cipherspectrum'))
output_dir = os.path.join(script_dir, '..', 'Data', 'cipherspectrum')

process_algorithm_folders(base_data_dir, output_dir)
