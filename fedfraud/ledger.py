"""Permissioned Proof-of-Authority audit ledger (paper Sec. 3.2, Algorithm 2).

* Every client holds an Ed25519 key registered with the consortium.
* A client signs  (round, client_id, SHA-256(update), SHA-256(previous global model)).
  Binding the round number and the parent model hash prevents replay of an old update.
* M validators (e.g. one per founding bank plus a regulator/auditor node) each hold
  an Ed25519 authority key.  Validators independently (i) check the client signature
  against the registry, (ii) check freshness (round & parent hash), and (iii) run the
  update-screening rule supplied by the aggregator (norm / cosine tests) and vote.
* A block is appended when at least ceil(psi * M) validators approve it.  The block
  proposer rotates round-robin among validators (no single host controls the log).
* Only hashes, scores, verdicts and signatures are stored on chain; model weights
  stay off chain.

Signature checks establish *authenticity* and *integrity*; they do NOT establish that
an update is benign.  Benignness is approximated by the screening rule, whose verdict
is what gets recorded and what drives the trust score.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def merkle_root(leaves: list[str]) -> str:
    if not leaves:
        return sha256(b"")
    lvl = leaves[:]
    while len(lvl) > 1:
        if len(lvl) % 2:
            lvl.append(lvl[-1])
        lvl = [sha256((lvl[i] + lvl[i + 1]).encode()) for i in range(0, len(lvl), 2)]
    return lvl[0]


@dataclass
class Block:
    height: int
    round: int
    prev_hash: str
    proposer: int
    records: list
    merkle: str
    global_hash: str
    timestamp: float
    signatures: dict = field(default_factory=dict)

    def header(self) -> bytes:
        return json.dumps([self.height, self.round, self.prev_hash, self.proposer, self.merkle,
                           self.global_hash, round(self.timestamp, 6)]).encode()

    @property
    def hash(self) -> str:
        return sha256(self.header())


class PoALedger:
    def __init__(self, n_clients: int, n_validators: int = 3, psi: float = 2 / 3):
        self.client_keys = [Ed25519PrivateKey.generate() for _ in range(n_clients)]
        self.client_pub = [k.public_key() for k in self.client_keys]
        self.val_keys = [Ed25519PrivateKey.generate() for _ in range(n_validators)]
        self.val_pub = [k.public_key() for k in self.val_keys]
        self.M = n_validators
        self.quorum = math.ceil(psi * n_validators)
        self.chain: list[Block] = []
        self.submitted = [0] * n_clients
        self.accepted = [0] * n_clients
        self.seen_digests: set[str] = set()
        self.timing = dict(hash=0.0, sign=0.0, verify=0.0, block=0.0)
        self.stats = dict(tx=0, tx_ok=0, rejected_sig=0, rejected_replay=0, rejected_screen=0)
        genesis = Block(0, 0, "0" * 64, 0, [], merkle_root([]), "", time.time())
        self.chain.append(genesis)

    # ---------------- client side ----------------
    def client_submit(self, k: int, rnd: int, update_bytes: bytes, parent_hash: str, delta: float):
        t0 = time.perf_counter()
        uh = sha256(update_bytes)
        t1 = time.perf_counter()
        payload = json.dumps([rnd, k, uh, parent_hash, round(float(delta), 8)]).encode()
        sig = self.client_keys[k].sign(payload)
        t2 = time.perf_counter()
        self.timing["hash"] += t1 - t0
        self.timing["sign"] += t2 - t1
        return dict(round=rnd, client=k, update_hash=uh, parent=parent_hash, delta=float(delta),
                    payload=payload, sig=sig)

    # ---------------- validator side ----------------
    def validate_round(self, rnd: int, txs: list, parent_hash: str, screen_ok: dict, signer_override=None):
        """Each validator checks every tx and votes; returns set of accepted client ids."""
        t0 = time.perf_counter()
        accepted, records = set(), []
        for tx in txs:
            k = tx["client"]
            self.submitted[k] += 1
            self.stats["tx"] += 1
            votes = 0
            reason = "ok"
            pub = self.client_pub[k] if signer_override is None else signer_override.get(k, self.client_pub[k])
            for v in range(self.M):
                ok = True
                try:
                    pub.verify(tx["sig"], tx["payload"])
                except InvalidSignature:
                    ok, reason = False, "bad_signature"
                if ok and (tx["round"] != rnd or tx["parent"] != parent_hash or
                           (tx["update_hash"] + str(k)) in self.seen_digests):
                    ok, reason = False, "replay_or_stale"
                if ok and not screen_ok.get(k, True):
                    ok, reason = False, "screen_reject"
                votes += int(ok)
            verdict = votes >= self.quorum
            if verdict:
                accepted.add(k)
                self.accepted[k] += 1
                self.stats["tx_ok"] += 1
                self.seen_digests.add(tx["update_hash"] + str(k))
            else:
                key = {"bad_signature": "rejected_sig", "replay_or_stale": "rejected_replay"}.get(reason, "rejected_screen")
                self.stats[key] += 1
            records.append(dict(client=k, update_hash=tx["update_hash"], delta=tx["delta"],
                                votes=votes, accepted=bool(verdict), reason=reason))
        self.timing["verify"] += time.perf_counter() - t0
        return accepted, records

    def append_block(self, rnd: int, records: list, global_bytes: bytes):
        t0 = time.perf_counter()
        gh = sha256(global_bytes)
        leaves = [sha256(json.dumps(r, sort_keys=True).encode()) for r in records]
        proposer = rnd % self.M
        b = Block(len(self.chain), rnd, self.chain[-1].hash, proposer, records, merkle_root(leaves), gh, time.time())
        hdr = b.header()
        sigs = {}
        for v in range(self.M):  # every validator co-signs the sealed header
            sigs[v] = self.val_keys[v].sign(hdr)
        b.signatures = sigs
        self.chain.append(b)
        self.timing["block"] += time.perf_counter() - t0
        return b

    def trust(self, k: int) -> float:
        """Laplace-smoothed acceptance ratio  tau_k = (V_k + 1) / (S_k + 2)."""
        return (self.accepted[k] + 1) / (self.submitted[k] + 2)

    # ---------------- audit ----------------
    def verify_chain(self) -> bool:
        for i in range(1, len(self.chain)):
            b, p = self.chain[i], self.chain[i - 1]
            if b.prev_hash != p.hash:
                return False
            leaves = [sha256(json.dumps(r, sort_keys=True).encode()) for r in b.records]
            if merkle_root(leaves) != b.merkle:
                return False
            hdr = b.header()
            good = 0
            for v, s in b.signatures.items():
                try:
                    self.val_pub[v].verify(s, hdr); good += 1
                except InvalidSignature:
                    pass
            if good < self.quorum:
                return False
        return True

    def size_bytes(self) -> int:
        tot = 0
        for b in self.chain:
            tot += len(b.header()) + 64 * len(b.signatures) + sum(len(json.dumps(r)) for r in b.records)
        return tot
