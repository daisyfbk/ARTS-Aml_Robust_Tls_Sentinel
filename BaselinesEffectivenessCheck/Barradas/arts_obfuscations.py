import random
import numpy as np
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    recall_score,
    precision_score,
    confusion_matrix,
)

# ==============================================================================
# COSTANTI DI OBFUSCATION E PROTOCOLLO TLS 1.3 (RFC 8446 / RFC 7685)
# ==============================================================================
K = 20
IDP_Q = 0.45
INP_P = 0.75
IBP_PB = 0.45
APR_FACTOR_MIN = 0.05
APR_FACTOR_MAX = 12.0
HANDSHAKE_LIMIT = 8

TLS13_MIN_ENC_LEN = 17        # 0B payload + 1B inner type + 16B AEAD tag (chaff AppData, RFC 8446 § 5.4)
TLS13_MIN_HS_ENC_LEN = 18     # 1B min handshake payload + 17B overhead (RFC 8446 § 5.4)
TLS13_MAX_ENC_LEN = 16401     # 2^14 + 1B inner type + 16B AEAD tag (RFC 8446 § 5.2 & App. B.4)
TLS13_OVERHEAD = 17           # Overhead AEAD + inner ContentType per ogni record TLS 1.3
TLS13_CLOSE_NOTIFY = 19       # 2B alert + 1B inner type + 16B AEAD tag
TLS13_CCS_LEN = 1             # ChangeCipherSpec dummy payload (RFC 8446 § 5 & App. D.4)

BENIGN_SIZE_BUCKETS = [64, 128, 256, 512, 1024, 1380, 1460, 2048, 4096, 8192]


# ==============================================================================
# FUNZIONI DI PARSING E OBFUSCATION TLS 1.3
# ==============================================================================
def find_tls13_handshake_end(flow, fallback_limit=HANDSHAKE_LIMIT):
    """
    Trova l'indice (incluso) del 'Client Finished' in un flusso TLS 1.3:
    primo record C2S cifrato (>= 18B) dopo ServerHello e almeno un record S2C cifrato (>= 18B).
    Evita falsi positivi su HelloRetryRequest + secondo ClientHello.
    """
    seen_server_hello = False
    seen_s2c_encrypted = False
    for i, pkt in enumerate(flow):
        if i == 0:
            continue
        if pkt["length"] == TLS13_CCS_LEN:
            continue
        if pkt["direction"] == -1:
            if not seen_server_hello:
                seen_server_hello = True
            elif pkt["length"] >= TLS13_MIN_HS_ENC_LEN:
                seen_s2c_encrypted = True
        elif (
            seen_server_hello
            and seen_s2c_encrypted
            and pkt["direction"] == 1
            and pkt["length"] >= TLS13_MIN_HS_ENC_LEN
        ):
            return i
    return min(len(flow) - 1, fallback_limit - 1)


def has_completed_tls13_handshake(flow, hs_end):
    """Verifica che hs_end corrisponda effettivamente a un Client Finished C2S cifrato post-S2C."""
    if not flow or hs_end <= 0 or hs_end >= len(flow):
        return False
    cf = flow[hs_end]
    if cf["direction"] != 1 or cf["length"] < TLS13_MIN_HS_ENC_LEN:
        return False
    return any(
        p["direction"] == -1 and p["length"] >= TLS13_MIN_HS_ENC_LEN
        for p in flow[1:hs_end]
    )


def is_immutable_record(pkt, idx, hs_end):
    """
    Restituisce True se il record non deve essere alterato/splittato:
    - ClientHello (idx == 0)
    - ChangeCipherSpec (length == 1)
    - Close Notify (length == 19)
    - Qualsiasi record < 17 byte
    """
    if idx == 0:
        return True
    if (
        pkt["length"] == TLS13_CCS_LEN
        or pkt["length"] < TLS13_MIN_ENC_LEN
        or pkt["length"] == TLS13_CLOSE_NOTIFY
    ):
        return True
    return False


def _sample_realistic_ch_length(current_len):
    """
    Campiona una lunghezza ClientHello RFC 7685 valida:
    - garantisce delta == 0 oppure delta >= 4 (header minimo 4B dell'estensione 0x0015)
    - non supera mai 2^14 = 16384B (limite massimo di un singolo record TLSPlaintext, RFC 8446 § 5.1)
    """
    mode = np.random.choice(["boringssl_512", "extended_mss", "pq_ech"], p=[0.45, 0.35, 0.20])
    if mode == "boringssl_512":
        target = 512
    elif mode == "extended_mss":
        target = int(np.random.randint(513, 1456))
    else:
        target = int(np.random.randint(1545, 2146))

    if target <= current_len:
        return current_len
    if target - current_len < 4:
        target = current_len + 4
    return min(16384, target)


def _coalesce_handshake_records(records, max_len=TLS13_MAX_ENC_LEN):
    """
    Fonde record handshake cifrati consecutivi nella stessa direzione (RFC 8446 § 5.1),
    risparmiando 17B di overhead per ogni record accorpato senza superare 16401B.
    """
    if len(records) <= 1:
        return [r.copy() for r in records]

    merged = [records[0].copy()]
    for nxt in records[1:]:
        cur = merged[-1]
        net_hs_payload = max(1, nxt["length"] - TLS13_OVERHEAD)
        if cur["length"] + net_hs_payload <= max_len:
            cur["length"] = int(cur["length"] + net_hs_payload)
        else:
            merged.append(nxt.copy())
    return merged


def split_tls13_record_multi(pkt, max_parts=4, exact_parts=None):
    """
    Splitta un record handshake TLS 1.3 cifrato in N frammenti RFC 8446 § 5.4 compliant:
    - ogni frammento ha almeno 1B di payload handshake + 17B overhead (= 18B)
    - richiede record sorgente >= 64B per evitare di splittare record già dominati da padding
    """
    if pkt["length"] < 64:
        return [pkt.copy()]

    hs_payload_len = pkt["length"] - TLS13_OVERHEAD
    max_possible = min(max_parts, hs_payload_len // 16)
    if max_possible < 2:
        return [pkt.copy()]

    if exact_parts is not None:
        n_parts = int(np.clip(exact_parts, 2, max_possible))
    else:
        n_parts = int(np.random.randint(2, max_possible + 1))

    cuts = sorted(random.sample(range(1, hs_payload_len), n_parts - 1))
    boundaries = [0] + cuts + [hs_payload_len]

    fragments = []
    for idx in range(len(boundaries) - 1):
        frag_payload = boundaries[idx + 1] - boundaries[idx]
        frag_iat = (
            pkt["iat"]
            if idx == 0
            else (0.0 if np.random.random() < 0.75 else float(np.random.uniform(0.0001, 0.0015)))
        )
        fragments.append({
            "length": int(min(TLS13_MAX_ENC_LEN, frag_payload + TLS13_OVERHEAD)),
            "direction": pkt["direction"],
            "iat": frag_iat,
        })
    return fragments


def merge_consecutive_tls13_records(flow, hs_end, merge_prob=0.45):
    """
    Record Coalescing post-handshake (RFC 8446 § 5.1):
    - Fonde solo record Application Data consecutivi nella stessa direzione (>= 32B e dopo hs_end + 2)
      per non mescolare ContentType diversi (NewSessionTicket/KeyUpdate 0x16 vs AppData 0x17).
    - Rispetta la chiusura direzionale dopo close_notify (RFC 8446 § 6.1) e il limite 16401B.
    """
    if not has_completed_tls13_handshake(flow, hs_end) or len(flow) <= hs_end + 2:
        return [p.copy() for p in flow]

    result = [p.copy() for p in flow[: hs_end + 1]]
    closed_dirs = set()
    i = hs_end + 1
    while i < len(flow):
        curr = flow[i].copy()
        if curr["length"] == TLS13_CLOSE_NOTIFY:
            closed_dirs.add(curr["direction"])

        can_merge_curr = (
            i >= hs_end + 3
            and curr["direction"] not in closed_dirs
            and not is_immutable_record(curr, i, hs_end)
            and curr["length"] >= 32
        )

        if (
            can_merge_curr
            and i + 1 < len(flow)
            and flow[i + 1]["direction"] == curr["direction"]
            and not is_immutable_record(flow[i + 1], i + 1, hs_end)
            and flow[i + 1]["length"] >= 32
            and (curr["length"] + flow[i + 1]["length"] - TLS13_OVERHEAD) <= TLS13_MAX_ENC_LEN
            and np.random.random() < merge_prob
        ):
            nxt = flow[i + 1]
            curr["length"] = int(curr["length"] + nxt["length"] - TLS13_OVERHEAD)
            if np.random.random() < 0.5:
                curr["iat"] = float(curr["iat"] + nxt["iat"])
            result.append(curr)
            i += 2
        else:
            result.append(curr)
            i += 1
    return result


def obfuscate_flow_idp(flow, q=IDP_Q, nst_prob=0.5):
    """
    IDP (Inserting Dummy Records) - RFC 8446 Compliant:
    - Inietta NewSessionTicket (S2C) solo se Client Finished è confermato.
    - Non inietta mai pacchetti in una direzione dopo che ha inviato close_notify (RFC 8446 § 6.1).
    """
    if not flow:
        return []
    hs_end = find_tls13_handshake_end(flow)
    if not has_completed_tls13_handshake(flow, hs_end):
        return [pkt.copy() for pkt in flow]

    augmented = [pkt.copy() for pkt in flow[: hs_end + 1]]

    if np.random.random() < nst_prob:
        n_tickets = int(np.random.randint(1, 3))
        for t_idx in range(n_tickets):
            augmented.append({
                "length": int(np.random.randint(180, 320)),
                "direction": -1,
                "iat": float(np.random.uniform(0.0005, 0.015)) if t_idx == 0 else 0.0,
            })

    closed_dirs = set()
    for pkt in flow[hs_end + 1 :]:
        pkt_copy = pkt.copy()
        is_cn = pkt_copy["length"] == TLS13_CLOSE_NOTIFY

        if not is_cn and np.random.random() < q:
            burst_len = int(np.random.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
            mode = np.random.choice(["keepalive_pingpong", "mtu_decoy_burst", "coalesced_noise"])

            for b in range(burst_len):
                if mode == "keepalive_pingpong":
                    target_dir = pkt_copy["direction"] * (-1 if b % 2 == 0 else 1)
                    if target_dir in closed_dirs:
                        continue
                    d_iat = float(np.random.uniform(0.0002, 0.008))
                    dummy = {
                        "length": int(np.random.randint(TLS13_MIN_ENC_LEN, 90)),
                        "direction": target_dir,
                        "iat": d_iat,
                    }
                    if pkt_copy["iat"] > d_iat:
                        pkt_copy["iat"] = max(0.0001, pkt_copy["iat"] - d_iat)

                elif mode == "mtu_decoy_burst":
                    if pkt_copy["direction"] in closed_dirs:
                        continue
                    dummy = {
                        "length": int(np.random.randint(1100, 4096)),
                        "direction": pkt_copy["direction"],
                        "iat": float(np.random.uniform(0.001, 0.025)) if b == 0 else 0.0,
                    }

                else:  # coalesced_noise
                    if pkt_copy["direction"] in closed_dirs:
                        continue
                    dummy = {
                        "length": int(np.random.randint(64, 1400)),
                        "direction": pkt_copy["direction"],
                        "iat": pkt_copy["iat"] if b == 0 else 0.0,
                    }
                    pkt_copy["iat"] = 0.0

                augmented.append(dummy)

        if is_cn:
            closed_dirs.add(pkt_copy["direction"])
        augmented.append(pkt_copy)
    return augmented


def obfuscate_flow_apr(flow, factor_min=APR_FACTOR_MIN, factor_max=APR_FACTOR_MAX):
    """
    APR (Altered Packet Rate) - Multi-Regime Timing Shaping:
    - Evita RTT nulli (iat = 0.0) sulle inversioni di direzione.
    """
    if not flow:
        return []
    augmented = []
    hs_end = find_tls13_handshake_end(flow)
    regime = np.random.choice(["bimodal_web", "heavy_log_jitter", "de_and_re_coalesce"])

    for i, pkt in enumerate(flow):
        pkt_copy = pkt.copy()
        if i == 0:
            pkt_copy["iat"] = 0.0
        elif i <= hs_end:
            if pkt_copy["iat"] > 0.0:
                pkt_copy["iat"] = pkt_copy["iat"] * float(np.random.uniform(0.2, 4.0))
        else:
            prev_dir = augmented[-1]["direction"] if augmented else pkt_copy["direction"]
            dir_changed = pkt_copy["direction"] != prev_dir

            if regime == "bimodal_web":
                if dir_changed and np.random.random() < 0.65:
                    pkt_copy["iat"] = float(np.random.uniform(0.08, 1.8))
                elif dir_changed:
                    pkt_copy["iat"] = float(np.random.uniform(0.0002, 0.008))
                else:
                    pkt_copy["iat"] = 0.0 if np.random.random() < 0.4 else float(np.random.uniform(0.0001, 0.004))

            elif regime == "heavy_log_jitter":
                if pkt_copy["iat"] > 0.0:
                    log_factor = float(np.exp(np.random.uniform(np.log(factor_min), np.log(factor_max))))
                    additive_spike = float(np.random.exponential(0.15)) if np.random.random() < 0.35 else 0.0
                    pkt_copy["iat"] = max(1e-5, pkt_copy["iat"] * log_factor + additive_spike)
                elif np.random.random() < 0.35 or dir_changed:
                    pkt_copy["iat"] = float(np.random.uniform(0.001, 0.025))

            else:  # de_and_re_coalesce
                if pkt_copy["iat"] == 0.0 and (np.random.random() < 0.5 or dir_changed):
                    pkt_copy["iat"] = float(np.random.uniform(0.002, 0.05))
                elif pkt_copy["iat"] > 0.0 and not dir_changed and np.random.random() < 0.5:
                    pkt_copy["iat"] = 0.0
                elif pkt_copy["iat"] > 0.0:
                    pkt_copy["iat"] = pkt_copy["iat"] * float(np.random.uniform(factor_min, factor_max))

        augmented.append(pkt_copy)
    return augmented


def obfuscate_flow_inp(flow, p=INP_P):
    """
    INP (TLS 1.3 Inner Plaintext Zero-Padding) - RFC 8446 § 5.4 Compliant (max 16401B).
    """
    if not flow:
        return []
    hs_end = find_tls13_handshake_end(flow)
    augmented = []
    pad_strategy = np.random.choice(["bucket_align", "mtu_or_jumbo", "heavy_random"])

    for i, pkt in enumerate(flow):
        pkt_copy = pkt.copy()
        if i > hs_end and not is_immutable_record(pkt_copy, i, hs_end):
            if np.random.random() < p:
                curr_len = pkt_copy["length"]

                if pad_strategy == "bucket_align":
                    larger_buckets = [b for b in BENIGN_SIZE_BUCKETS if b > curr_len + 64]
                    if larger_buckets:
                        target = int(random.choice(larger_buckets[:3]))
                        jitter_b = int(np.random.randint(-15, 32))
                        pkt_copy["length"] = int(min(TLS13_MAX_ENC_LEN, max(curr_len, target + jitter_b)))
                    else:
                        pkt_copy["length"] = int(min(TLS13_MAX_ENC_LEN, curr_len + int(np.random.randint(256, 2048))))

                elif pad_strategy == "mtu_or_jumbo":
                    if curr_len < 1300 and np.random.random() < 0.7:
                        pkt_copy["length"] = int(np.random.randint(1340, 1461))
                    else:
                        pkt_copy["length"] = int(min(TLS13_MAX_ENC_LEN, curr_len + int(np.random.randint(1024, 6000))))

                else:  # heavy_random
                    pad_bytes = int(np.random.randint(200, 3500))
                    pkt_copy["length"] = int(min(TLS13_MAX_ENC_LEN, curr_len + pad_bytes))

                if pkt_copy["iat"] > 0.0:
                    jitter = float(np.exp(np.random.uniform(np.log(0.25), np.log(4.0))))
                    micro_noise = float(np.random.uniform(0.0, 0.04))
                    pkt_copy["iat"] = max(1e-5, pkt_copy["iat"] * jitter + micro_noise)

        augmented.append(pkt_copy)
    return augmented


def obfuscate_flow_ibp(flow, benign_pool, p_b=IBP_PB, burst_min=1, burst_max=3):
    """
    IBP (Inserting Benign Packets) - RFC 8446 Compliant:
    - Inietta solo dopo Client Finished confermato e rispetta close_notify per direzione.
    """
    if not flow or not benign_pool:
        return [pkt.copy() for pkt in flow]

    hs_end = find_tls13_handshake_end(flow)
    if not has_completed_tls13_handshake(flow, hs_end):
        return [pkt.copy() for pkt in flow]

    augmented = [pkt.copy() for pkt in flow[: hs_end + 1]]
    closed_dirs = set()

    for pkt in flow[hs_end + 1 :]:
        pkt_copy = pkt.copy()
        is_cn = pkt_copy["length"] == TLS13_CLOSE_NOTIFY

        if not is_cn and np.random.random() < p_b:
            donor_seq = random.choice(benign_pool)
            if donor_seq:
                burst_size = min(len(donor_seq), int(np.random.randint(burst_min, burst_max + 1)))
                start_idx = int(np.random.randint(0, max(1, len(donor_seq) - burst_size + 1)))
                for b_idx, b_pkt in enumerate(donor_seq[start_idx : start_idx + burst_size]):
                    if b_pkt["direction"] in closed_dirs:
                        continue
                    benign_copy = b_pkt.copy()
                    benign_copy["length"] = int(np.clip(benign_copy["length"], TLS13_MIN_ENC_LEN, TLS13_MAX_ENC_LEN))
                    if b_idx == 0 and benign_copy["iat"] <= 0.0:
                        benign_copy["iat"] = float(np.random.uniform(0.001, 0.025))
                    augmented.append(benign_copy)

        if is_cn:
            closed_dirs.add(pkt_copy["direction"])
        augmented.append(pkt_copy)
    return augmented


def obfuscate_flow_handshake_padding(
    flow,
    handshake_pool,
    handshake_limit=HANDSHAKE_LIMIT,
    ch_pad_prob=0.5,
    cf_pad_prob=0.6,
    s2c_morph_prob=0.65,
    coalesce_prob=0.40,
    ccs_toggle_prob=0.30,
    post_hs_chaff_prob=0.45,
):
    """
    HPO (Handshake Padding, Flight Coalescing/Splitting, Single-CCS Toggle & Post-HS Chaff)
    100% conforme a RFC 8446 e RFC 7685.
    """
    if not flow:
        return []

    target_profile = random.choice(handshake_pool) if handshake_pool else None
    hs_end = find_tls13_handshake_end(flow, fallback_limit=handshake_limit)
    augmented = [pkt.copy() for pkt in flow]

    has_valid_cf = (
        0 < hs_end < len(augmented)
        and augmented[hs_end]["direction"] == 1
        and augmented[hs_end]["length"] >= TLS13_MIN_HS_ENC_LEN
    )

    # 1. ClientHello Padding Extension (RFC 7685 § 3)
    if augmented[0]["direction"] == 1 and np.random.random() < ch_pad_prob:
        augmented[0]["length"] = int(_sample_realistic_ch_length(augmented[0]["length"]))

    # 2. Client Finished Record Padding (RFC 8446 § 5.4)
    if has_valid_cf and np.random.random() < cf_pad_prob:
        augmented[hs_end]["length"] = int(min(
            TLS13_MAX_ENC_LEN,
            augmented[hs_end]["length"] + int(np.random.randint(64, 900)),
        ))

    s2c_cleartext_idx = None
    s2c_enc_indices = []
    has_any_c2s_ccs = False
    has_any_s2c_ccs = False

    for i in range(1, min(hs_end + 1, len(augmented))):
        pkt = augmented[i]
        if pkt["length"] == TLS13_CCS_LEN:
            if pkt["direction"] == 1:
                has_any_c2s_ccs = True
            elif pkt["direction"] == -1:
                has_any_s2c_ccs = True
            continue

        if pkt["direction"] == -1:
            if s2c_cleartext_idx is None:
                s2c_cleartext_idx = i
            elif pkt["length"] >= TLS13_MIN_HS_ENC_LEN:
                s2c_enc_indices.append(i)

    # 3. Reshape del flight cifrato S2C
    morphed_s2c = []
    unmatched_prof_lengths = []

    if s2c_enc_indices:
        s2c_records = [augmented[idx].copy() for idx in s2c_enc_indices]

        if target_profile:
            if len(s2c_records) > 1 and len(target_profile) < len(s2c_records) and np.random.random() < coalesce_prob:
                s2c_records = _coalesce_handshake_records(s2c_records)

            prof_cursor = 0
            max_s2c_records = max(len(s2c_records), K - 6)

            for idx_r, rec in enumerate(s2c_records):
                remaining_prof = len(target_profile) - prof_cursor
                remaining_src = len(s2c_records) - idx_r
                room_left = max_s2c_records - (len(morphed_s2c) + remaining_src - 1)

                if (
                    remaining_prof > remaining_src
                    and room_left > 1
                    and rec["length"] >= 64
                    and np.random.random() < s2c_morph_prob
                ):
                    desired_parts = min(remaining_prof - remaining_src + 1, room_left, 4)
                    frags = split_tls13_record_multi(rec, max_parts=desired_parts, exact_parts=desired_parts)
                else:
                    frags = [rec.copy()]

                for f_pkt in frags:
                    if prof_cursor < len(target_profile):
                        t_len = int(target_profile[prof_cursor])
                        if f_pkt["length"] < t_len:
                            f_pkt["length"] = int(min(TLS13_MAX_ENC_LEN, t_len))
                        prof_cursor += 1
                    morphed_s2c.append(f_pkt)

            if prof_cursor < len(target_profile):
                unmatched_prof_lengths = [int(x) for x in target_profile[prof_cursor:]]
        else:
            for rec in s2c_records:
                r_mod = rec.copy()
                if np.random.random() < s2c_morph_prob:
                    r_mod["length"] = int(min(TLS13_MAX_ENC_LEN, r_mod["length"] + int(np.random.randint(128, 2048))))
                morphed_s2c.append(r_mod)

    new_flow = []
    enc_set = set(s2c_enc_indices)
    s2c_inserted = False

    for i, pkt in enumerate(augmented):
        if i == 0:
            new_flow.append(pkt.copy())
            if has_valid_cf and not has_any_c2s_ccs and np.random.random() < ccs_toggle_prob:
                new_flow.append({
                    "length": TLS13_CCS_LEN,
                    "direction": 1,
                    "iat": 0.0 if np.random.random() < 0.85 else float(np.random.uniform(0.0001, 0.001)),
                })
            continue

        if i == s2c_cleartext_idx:
            new_flow.append(pkt.copy())
            if has_valid_cf and not has_any_s2c_ccs and np.random.random() < ccs_toggle_prob:
                new_flow.append({
                    "length": TLS13_CCS_LEN,
                    "direction": -1,
                    "iat": 0.0 if np.random.random() < 0.85 else float(np.random.uniform(0.0001, 0.001)),
                })
            continue

        if pkt["length"] == TLS13_CCS_LEN and i <= hs_end and np.random.random() < ccs_toggle_prob:
            continue

        if i in enc_set:
            if not s2c_inserted:
                new_flow.extend(morphed_s2c)
                s2c_inserted = True
        else:
            new_flow.append(pkt.copy())

            if has_valid_cf and i == hs_end:
                if len(new_flow) < K - 2 and np.random.random() < post_hs_chaff_prob:
                    new_flow.append({
                        "length": int(np.random.randint(TLS13_MIN_ENC_LEN, 320)),
                        "direction": 1,
                        "iat": 0.0 if np.random.random() < 0.75 else float(np.random.uniform(0.0001, 0.002)),
                    })
                for extra_len in unmatched_prof_lengths:
                    if len(new_flow) >= K - 1:
                        break
                    if np.random.random() < post_hs_chaff_prob:
                        new_flow.append({
                            "length": int(np.clip(extra_len, TLS13_MIN_ENC_LEN, TLS13_MAX_ENC_LEN)),
                            "direction": -1,
                            "iat": float(np.random.uniform(0.0002, 0.005)),
                        })

    return new_flow


def obfuscate_flow_combined(flow, benign_pool=None, handshake_pool=None):
    """
    Full Combined Obfuscation (Test Scenario 7) - 100% TLS 1.3 Compliant.
    """
    if not flow:
        return []

    aug = obfuscate_flow_handshake_padding(
        flow,
        handshake_pool,
        handshake_limit=HANDSHAKE_LIMIT,
        ch_pad_prob=0.70,
        cf_pad_prob=0.70,
        s2c_morph_prob=0.70,
        coalesce_prob=0.45,
        ccs_toggle_prob=0.35,
        post_hs_chaff_prob=0.45,
    )
    hs_end = find_tls13_handshake_end(aug, fallback_limit=HANDSHAKE_LIMIT)

    if not has_completed_tls13_handshake(aug, hs_end):
        return obfuscate_flow_apr(aug, factor_min=APR_FACTOR_MIN, factor_max=APR_FACTOR_MAX)[:K]

    if np.random.random() < 0.45:
        aug = merge_consecutive_tls13_records(aug, hs_end, merge_prob=0.45)
        hs_end = find_tls13_handshake_end(aug, fallback_limit=HANDSHAKE_LIMIT)

    combined_stream = [pkt.copy() for pkt in aug[: hs_end + 1]]

    if len(combined_stream) <= K - 5 and np.random.random() < 0.45:
        combined_stream.append({
            "length": int(np.random.randint(180, 340)),
            "direction": -1,
            "iat": float(np.random.uniform(0.0005, 0.015)),
        })

    closed_dirs = set()
    injected_count = 0
    max_data_injections = 5

    for pkt in aug[hs_end + 1 :]:
        if len(combined_stream) >= K + 2:
            break

        pkt_copy = pkt.copy()
        is_close_notify = pkt_copy["length"] == TLS13_CLOSE_NOTIFY

        if not is_close_notify and injected_count < max_data_injections and np.random.random() < 0.45:
            if benign_pool and np.random.random() < 0.50:
                donor_seq = random.choice(benign_pool)
                if donor_seq:
                    burst_size = min(len(donor_seq), int(np.random.randint(1, 3)))
                    start_idx = int(np.random.randint(0, max(1, len(donor_seq) - burst_size + 1)))
                    for b_idx, b_pkt in enumerate(donor_seq[start_idx : start_idx + burst_size]):
                        if b_pkt["direction"] in closed_dirs or injected_count >= max_data_injections:
                            continue
                        b_copy = b_pkt.copy()
                        b_copy["length"] = int(np.clip(b_copy["length"], TLS13_MIN_ENC_LEN, TLS13_MAX_ENC_LEN))
                        if b_idx == 0 and b_copy["iat"] <= 0.0:
                            b_copy["iat"] = float(np.random.uniform(0.001, 0.02))
                        combined_stream.append(b_copy)
                        injected_count += 1
            else:
                if np.random.random() < 0.5:
                    target_dir = pkt_copy["direction"] * -1
                    if target_dir not in closed_dirs:
                        combined_stream.append({
                            "length": int(np.random.randint(TLS13_MIN_ENC_LEN, 110)),
                            "direction": target_dir,
                            "iat": float(np.random.uniform(0.0002, 0.006)),
                        })
                        injected_count += 1
                elif pkt_copy["direction"] not in closed_dirs:
                    combined_stream.append({
                        "length": int(np.random.randint(300, 1420)),
                        "direction": pkt_copy["direction"],
                        "iat": float(np.random.uniform(0.001, 0.025)),
                    })
                    injected_count += 1

        if is_close_notify:
            closed_dirs.add(pkt_copy["direction"])

        if not is_close_notify and pkt_copy["length"] >= 64 and np.random.random() < 0.35:
            frags = split_tls13_record_multi(pkt_copy, max_parts=2)
            combined_stream.extend(frags)
        else:
            combined_stream.append(pkt_copy)

    combined_stream = obfuscate_flow_inp(combined_stream, p=0.65)
    combined_stream = obfuscate_flow_apr(
        combined_stream,
        factor_min=APR_FACTOR_MIN,
        factor_max=APR_FACTOR_MAX,
    )

    return combined_stream[:K]


# ==============================================================================
# DONOR POOLS PER IBP E HPO
# ==============================================================================
def build_benign_pool(background_traffic, num_samples=100):
    benign_pool = []
    sampled_flows = random.sample(background_traffic, k=min(num_samples * 2, len(background_traffic)))

    for flow in sampled_flows:
        if len(flow) < 4:
            continue
        hs_end = find_tls13_handshake_end(flow)
        app_data_records = [
            pkt.copy()
            for pkt in flow[hs_end + 1 :]
            if pkt["length"] >= TLS13_MIN_ENC_LEN and pkt["length"] != TLS13_CLOSE_NOTIFY
        ]
        if len(app_data_records) > 0:
            start_idx = np.random.randint(0, max(1, len(app_data_records) - 8))
            end_idx = min(len(app_data_records), start_idx + 8)
            benign_pool.append(app_data_records[start_idx:end_idx])
            if len(benign_pool) >= num_samples:
                break

    return benign_pool


def build_benign_handshake_pool(benign_flows, handshake_limit=HANDSHAKE_LIMIT):
    pool = []
    for flow in benign_flows:
        if len(flow) < 4:
            continue
        hs_end = find_tls13_handshake_end(flow, fallback_limit=handshake_limit)
        s2c_seen = 0
        s2c_enc_lengths = []
        for i in range(1, hs_end + 1):
            if flow[i]["direction"] == -1:
                s2c_seen += 1
                if s2c_seen > 1 and flow[i]["length"] >= TLS13_MIN_ENC_LEN:
                    s2c_enc_lengths.append(int(flow[i]["length"]))
        if s2c_enc_lengths:
            pool.append(s2c_enc_lengths)
    return pool


# ==============================================================================
# VALUTAZIONE UNIFICATA SUI 7 SCENARI DI OBFUSCATION
# ==============================================================================
def evaluate_model_on_scenario(model, x_test, y_test):
    preds = model.predict(x_test)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(x_test)[:, 1]
    else:
        probs = preds.astype(np.float64)

    f1 = f1_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)
    precision = precision_score(y_test, preds, zero_division=0)
    try:
        auc = roc_auc_score(y_test, probs)
    except ValueError:
        auc = 0.0

    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    fpr = fp / max(tn + fp, 1)

    return {
        "f1": float(f1),
        "recall": float(recall),
        "precision": float(precision),
        "auc": float(auc),
        "fpr": float(fpr),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def run_complete_obfuscation_test(
    models_dict,
    test_flows,
    test_labels,
    benign_pool,
    handshake_pool,
    feature_extractor_fn,
):
    """
    Applica ciascuno dei 7 scenari SOLO ai flussi malevoli (label == 1),
    converte i flussi tramite `feature_extractor_fn` e valuta i modelli.
    """
    scenarios = [
        ("1. Clean (No Obfuscation)", "Clean", None),
        ("2. IDP (Dummy Packets)", "IDP_Dummy", lambda f: obfuscate_flow_idp(f, q=IDP_Q)),
        ("3. APR (Altered Packet Rate)", "APR_Delay", lambda f: obfuscate_flow_apr(f)),
        ("4. INP (Noise Injection)", "INP_Noise", lambda f: obfuscate_flow_inp(f, p=INP_P)),
        ("5. IBP (Inserting Benign Packets)", "IBP_Benign", lambda f: obfuscate_flow_ibp(f, benign_pool, p_b=IBP_PB)),
        ("6. Targeted Handshake Padding (HPO)", "Handshake_Morphing", lambda f: obfuscate_flow_handshake_padding(f, handshake_pool)),
        ("7. FULL COMBINED Obfuscation", "Full_Combined", lambda f: obfuscate_flow_combined(f, benign_pool=benign_pool, handshake_pool=handshake_pool)),
    ]

    y_test = np.asarray(test_labels, dtype=np.int64)
    all_results = {m_name: {} for m_name in models_dict}

    for title, key, obf_fn in scenarios:
        print(f"\n{'-' * 70}")
        print(f"Scenario: {title}")
        print(f"{'-' * 70}")

        random.seed(42)
        np.random.seed(42)

        if obf_fn is None:
            scenario_flows = test_flows
        else:
            scenario_flows = [
                obf_fn(flow) if label == 1 else flow
                for flow, label in zip(test_flows, test_labels)
            ]

        x_test_scenario = feature_extractor_fn(scenario_flows)

        for model_name, model in models_dict.items():
            metrics = evaluate_model_on_scenario(model, x_test_scenario, y_test)
            all_results[model_name][key] = metrics
            print(
                f"  [{model_name:14s}] "
                f"F1: {metrics['f1']:.4f} | "
                f"Recall (TPR): {metrics['recall']:.4f} | "
                f"Precision: {metrics['precision']:.4f} | "
                f"FPR: {metrics['fpr']:.4f} | "
                f"AUC: {metrics['auc']:.4f} | "
                f"(TP={metrics['tp']}, FN={metrics['fn']}, TN={metrics['tn']}, FP={metrics['fp']})"
            )

    return all_results


def print_summary_table(results):
    print(f"\n{'=' * 70}")
    print("SUMMARY TABLE (F1 / Recall / AUC)")
    print(f"{'=' * 70}")
    for model_name, scen_dict in results.items():
        print(f"\nModel: {model_name}")
        print(f"  {'Scenario':22s} | {'F1':>8s} | {'Recall':>8s} | {'FPR':>8s} | {'AUC':>8s}")
        print(f"  {'-' * 58}")
        for scen_name, m in scen_dict.items():
            print(f"  {scen_name:22s} | {m['f1']:8.4f} | {m['recall']:8.4f} | {m['fpr']:8.4f} | {m['auc']:8.4f}")