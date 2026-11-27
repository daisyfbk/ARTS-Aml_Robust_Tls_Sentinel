import os
import pickle
import shutil
import subprocess
import threading
from collections import deque
from multiprocessing import Pool, cpu_count
from tqdm.auto import tqdm

MAX_RECORDS = 20
N_JOBS = 4

TSHARK_FIELDS = [
    'frame.time_epoch',
    'ip.src',
    'ipv6.src',
    'ip.dst',
    'ipv6.dst',
    'tcp.srcport',
    'tcp.dstport',
    'udp.srcport',
    'udp.dstport',
    'tls.record.length',
    'tls.handshake.type',
    'tls.handshake.extensions.supported_version',
]


def find_pcap_files_recursive(input_folder):
    """Find all .pcap files in a folder and its subfolders."""
    found_files = []
    for root, dirs, files in os.walk(input_folder):
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for file_name in files:
            if file_name.startswith('._'):
                continue
            if file_name.lower().endswith('.pcap'):
                found_files.append(os.path.join(root, file_name))
    found_files.sort()
    return found_files


def split_field(value):
    if not value:
        return []
    return [item.strip() for item in value.strip().split(',') if item.strip()]


def extract_flows_from_single_pcap(pcap_path):
    """Process a single PCAP file and return a list of its TLS 1.3 flows at TLS Record level."""
    command = [
        'tshark', '-n', '-r', pcap_path,
        '-Y', 'tls.record',
        '-o', 'tcp.desegment_tcp_streams:TRUE',
        '-o', 'tls.desegment_ssl_records:TRUE',
        '-T', 'fields',
        '-E', 'separator=/t',
        '-E', 'occurrence=a',
    ]
    for field in TSHARK_FIELDS:
        command.extend(['-e', field])

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors='replace',
    )

    stderr_tail = deque(maxlen=20)

    def drain_stderr():
        for stderr_line in process.stderr:
            stderr_tail.append(stderr_line)

    stderr_thread = threading.Thread(target=drain_stderr)
    stderr_thread.start()

    flows = {}
    tuple_to_flow = {}
    next_flow_id = 0

    try:
        for line in process.stdout:
            line = line.rstrip('\r\n')
            if not line:
                continue

            parts = line.split('\t')
            if len(parts) < len(TSHARK_FIELDS):
                parts.extend([''] * (len(TSHARK_FIELDS) - len(parts)))
            row = dict(zip(TSHARK_FIELDS, parts))

            try:
                current_time = float(row['frame.time_epoch'])
            except (ValueError, TypeError):
                continue

            ip_src = row.get('ip.src') or row.get('ipv6.src')
            ip_dst = row.get('ip.dst') or row.get('ipv6.dst')
            port_src = row.get('tcp.srcport') or row.get('udp.srcport')
            port_dst = row.get('tcp.dstport') or row.get('udp.dstport')
            if not (ip_src and ip_dst and port_src and port_dst):
                continue

            handshake_types = split_field(row.get('tls.handshake.type'))
            supported_versions = split_field(row.get('tls.handshake.extensions.supported_version'))
            is_client_hello = '1' in handshake_types
            is_server_hello = '2' in handshake_types

            forward_key = (ip_src, port_src, ip_dst, port_dst)
            reverse_key = (ip_dst, port_dst, ip_src, port_src)

            if is_client_hello:
                flow_key = tuple_to_flow.get(forward_key)
                if flow_key is not None and flows[flow_key]['features']:
                    flow_key = None
                if flow_key is None:
                    flow_key = next_flow_id
                    next_flow_id += 1
                    flows[flow_key] = {
                        'features': [],
                        'last_time': current_time,
                        'is_tls13': False,
                    }
                    tuple_to_flow[forward_key] = flow_key
                direction = 1
            else:
                if forward_key in tuple_to_flow:
                    flow_key = tuple_to_flow[forward_key]
                    direction = 1
                elif reverse_key in tuple_to_flow:
                    flow_key = tuple_to_flow[reverse_key]
                    direction = -1
                else:
                    continue

            flow = flows[flow_key]

            if direction == -1 and is_server_hello and not flow['is_tls13']:
                for ver in supported_versions:
                    ver_low = ver.lower()
                    if '0x0304' in ver_low or '772' in ver_low:
                        flow['is_tls13'] = True
                        break

            if len(flow['features']) >= MAX_RECORDS:
                continue

            lengths = split_field(row.get('tls.record.length'))
            for length_raw in lengths:
                if len(flow['features']) >= MAX_RECORDS:
                    break
                try:
                    rec_len = int(length_raw)
                except ValueError:
                    continue

                if len(flow['features']) == 0:
                    iat = 0.0
                else:
                    iat = max(0.0, current_time - flow['last_time'])

                flow['features'].append({
                    'length': rec_len,
                    'direction': direction,
                    'iat': round(iat, 6),
                })
                flow['last_time'] = current_time

    except Exception as e:
        process.terminate()
        print(f"Error or truncated PCAP file ({pcap_path}). Skipping. Details: {e}")
        return []
    finally:
        process.stdout.close()
        stderr_thread.join()
        process.stderr.close()
        process.wait()

    return [
        data['features']
        for data in flows.values()
        if data['is_tls13'] and len(data['features']) > 0
    ]


def extract_features_folder_for_ml(input_folder, output_pkl):
    """Recursively search all PCAPs, process them in parallel, and save them into a single PKL."""
    if shutil.which('tshark') is None:
        raise RuntimeError("tshark not found in PATH. Install Wireshark/tshark first.")

    print(f"Starting folder exploration: {input_folder}")
    files_to_process = find_pcap_files_recursive(input_folder)

    if not files_to_process:
        print("Error: no .pcap file found in the specified folder.")
        return

    print(f"Found {len(files_to_process)} files to process on {N_JOBS} cores. Starting extraction\n")

    with Pool(N_JOBS) as pool:
        nested_flows = list(tqdm(
            pool.imap(extract_flows_from_single_pcap, files_to_process),
            total=len(files_to_process),
        ))

    all_anonymized_flows = [flow for file_flows in nested_flows for flow in file_flows]

    if "Benign" in input_folder:
        flows_key = 'benign_flows'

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
    target_folders = ['DoHBenign-NonDoH']

    if output_dir is None:
        output_dir = base_data_dir

    os.makedirs(output_dir, exist_ok=True)

    for folder_name in target_folders:
        output_pkl = os.path.join(output_dir, f"{folder_name}_flows.pkl")
        print(f"\nProcessing algorithm folder: {folder_name}")
        extract_features_folder_for_ml(os.path.join(base_data_dir, folder_name), output_pkl)


# --- EXECUTION ---
if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_data_dir = os.path.abspath(os.path.join(script_dir, '..', 'Datasets', 'DoH'))
    output_dir = os.path.join(script_dir, '..', 'Data', 'DoH')

    process_algorithm_folders(base_data_dir, output_dir)