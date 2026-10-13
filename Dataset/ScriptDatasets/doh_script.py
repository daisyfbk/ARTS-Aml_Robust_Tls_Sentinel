import pyshark
import pickle
import os
import re

def is_tls13_server_hello(pkt):
    """Detect whether the packet is a ServerHello (type=2) negotiating TLS 1.3."""
    if not hasattr(pkt, 'tls') or not hasattr(pkt.tls, 'handshake_type'):
        return False

    try:
        handshake_type_raw = str(pkt.tls.handshake_type)
        handshake_types = re.findall(r'\d+', handshake_type_raw)

        # If it is not a ServerHello, skip it
        if '2' not in handshake_types:
            return False

        # In TLS 1.3 the actual negotiated version is in the 'supported_version' extension
        if hasattr(pkt.tls, 'handshake_extensions_supported_version'):
            supported_version = str(pkt.tls.handshake_extensions_supported_version)
            # 0x0304 is the hexadecimal code for TLS 1.3 (772 in decimal)
            if '0x0304' in supported_version.lower() or '772' in supported_version:
                return True

        return False
    except AttributeError:
        return False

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
    """Process a single PCAP file and return a list of its TLS 1.3 flows."""
    cap = pyshark.FileCapture(pcap_path, display_filter='tls.record', keep_packets=False)

    flows = {}

    try:
        for pkt in cap:
            try:
                if 'TCP' in pkt:
                    transport_layer = pkt.tcp
                elif 'UDP' in pkt:
                    transport_layer = pkt.udp
                else:
                    continue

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

            if forward_key in flows:
                flow_key = forward_key
                direction = 1
            elif reverse_key in flows:
                flow_key = reverse_key
                direction = -1

                # If the flow is not yet marked as TLS 1.3, check whether this packet is the decisive ServerHello
                if not flows[flow_key]['is_tls13'] and is_tls13_server_hello(pkt):
                    flows[flow_key]['is_tls13'] = True
            else:
                if not is_client_hello(pkt):
                    continue

                flow_key = forward_key
                direction = 1
                flows[flow_key] = {
                    'features': [],
                    'last_time': float(pkt.sniff_timestamp),
                    'is_tls13': False
                }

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
    except Exception as e:
        print(f"Error or truncated PCAP file. Skipping to the next one. Details: {e}")

    cap.close()

    # Return ONLY the flows that successfully negotiated TLS 1.3
    tls13_flows_list = [data['features'] for data in flows.values() if data['is_tls13']]
    return tls13_flows_list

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

    if input_folder.endswith('benign'):
        flows_key = 'benign_flows'
    elif input_folder.endswith('malicious'):
        flows_key = 'malicious_flows'
    else:
        flows_key = 'all_flows'

    # Save everything under the selected key
    data_to_save = {
        flows_key: all_anonymized_flows
    }

    with open(output_pkl, 'wb') as f:
        pickle.dump(data_to_save, f)

    print(f"\n======================================")
    print(f"Extraction completed successfully")
    print(f"Total flows extracted and merged: {len(all_anonymized_flows)}")
    print(f"Aggregated file saved to: {output_pkl}")


def process_algorithm_folders(base_data_dir, output_dir=None):
    """Generate an aggregated PKL for each requested TLS algorithm folder."""
    target_folders = ['benign', 'malicious']

    if output_dir is None:
        output_dir = base_data_dir

    os.makedirs(output_dir, exist_ok=True)

    for folder_name in target_folders:
        output_pkl = os.path.join(output_dir, f"{folder_name}_flows.pkl")
        print(f"\nProcessing algorithm folder: {folder_name}")
        extract_features_folder_for_ml(os.path.join(base_data_dir, folder_name), output_pkl)


# --- EXECUTION ---
script_dir = os.path.dirname(os.path.abspath(__file__))
base_data_dir = os.path.abspath(os.path.join(script_dir, '..', 'RawData', 'DoH'))
output_dir = os.path.join(script_dir, '..', 'Data', 'DoH')

process_algorithm_folders(base_data_dir, output_dir)
