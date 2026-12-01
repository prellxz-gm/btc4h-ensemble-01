"""Variant A (weakest): core-long drift base + mean-reversion tactical leg + churn floor.

Speaks agent-fun/bars-replay/v1 through the vendored kit shim. One symbol (CBBTC),
long only, one open position, fully deterministic: no clock, no network, no random.

Plan, per batch:
  * fold the batch fills first (fills only count trades, never sent orders),
  * keep a rolling 60-bar log-price mean/std for the leg's z-score,
  * base: buy $100 every batch from seq 2 until $700 of build buys have filled,
  * leg: buy $200 on z < -0.8, top up $100 while leg value < $300, exit the whole
    leg on z > +0.3, 40 bars held, +0.40% or -0.80% versus leg cost,
  * churn: while the leg is flat, sell $105 / buy $100 pairs paced to 24 filled
    trades (12 by seq 100, 18 by seq 170, 24 by seq 210).
Sells go out before buys; every order sets max_slippage_bps 300.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"
BASE_TARGET = 700_000_000      # $700 of build buys, in quote units (scale 6)
BASE_STEP = 100_000_000        # $100 per build buy
LEG_ENTRY = 200_000_000        # $200 leg entry buy
LEG_ADD = 100_000_000          # $100 leg top-up buy
LEG_CAP = 300_000_000          # $300 max leg value
CHURN_SELL_VALUE = 105_000_000  # $105 churn sell, valued at the latest close
CHURN_BUY = 100_000_000        # $100 churn buy
TRADE_TARGET = 24              # filled-trade floor for the guardrail
MAX_SLIP_BPS = 300
Z_WINDOW = 60
Z_ENTRY = -0.8
Z_EXIT = 0.3
LEG_MAX_HOLD = 40
# Exit thresholds in integer bps against leg cost: +40 bps take-profit, -80 bps stop.
TP_NUM = 10040
SL_NUM = 9920
TP_DEN = 10000


def pace_target(seq):
    """Filled-trade floor the churn leg chases at this batch seq."""
    if seq <= 100:
        return 12
    if seq <= 170:
        return 18
    return 24


class Bot:
    def __init__(self):
        self.closes = []            # closes seen, one per batch that carried a bar
        self.base_spent = 0         # filled notional of build buys ("b" ids)
        self.filled_trades = 0      # filled own orders, every prefix
        self.leg_qty = 0            # leg quantity held (qty_scale 8)
        self.leg_cost = 0           # filled notional of leg buys
        self.leg_entry_bar = -1     # seq where the leg entry buy filled
        self.leg_exit_pending = False   # leg exit sell sent, outcome not yet seen
        self.churn_sell_pending = False  # churn sell sent, outcome not yet seen
        self.churn_buy_pending = False   # churn sell filled, buy owed next bar
        self.n_build = 0
        self.n_leg_buy = 0
        self.n_leg_sell = 0
        self.n_churn_sell = 0
        self.n_churn_buy = 0

    def fold_fills(self, state, batch):
        """Count only FILLED orders from this batch's fills; clear pending flags."""
        for fill in batch.get("fills", []):
            cid = fill.get("client_id", "")
            if cid.startswith("_"):
                continue
            if fill.get("status") != "filled":
                if cid.startswith("lx"):
                    self.leg_exit_pending = False
                elif cid.startswith("cs"):
                    self.churn_sell_pending = False
                continue
            self.filled_trades += 1
            if cid.startswith("lx"):
                self.leg_qty = 0
                self.leg_cost = 0
                self.leg_entry_bar = -1
                self.leg_exit_pending = False
            elif cid.startswith("l"):
                if self.leg_qty == 0:
                    self.leg_entry_bar = state.seq
                self.leg_qty += int(fill.get("qty", "0"))
                self.leg_cost += int(fill.get("notional_quote_units", "0"))
            elif cid.startswith("b"):
                self.base_spent += int(fill.get("notional_quote_units", "0"))
            elif cid.startswith("cs"):
                self.churn_sell_pending = False
                self.churn_buy_pending = True

    def zscore(self):
        """z of ln(close) against the last 60 closes, or None without 60 / no spread."""
        if len(self.closes) < Z_WINDOW:
            return None
        window = self.closes[-Z_WINDOW:]
        logs = [math.log(c) for c in window]
        mean = sum(logs) / Z_WINDOW
        var = sum((x - mean) * (x - mean) for x in logs) / Z_WINDOW
        std = math.sqrt(var)
        if std <= 0:
            return None
        return (logs[-1] - mean) / std

    def on_batch(self, state, batch):
        self.fold_fills(state, batch)
        for bar in batch.get("bars", []):
            if bar.get("symbol") == SYMBOL:
                self.closes.append(int(bar["c"]))
        close = state.close(SYMBOL)
        # Cold start: no history exists before seq 2, and warm-up bars never trade.
        if close is None or state.seq < 2 or state.warming_up:
            return []
        held = state.positions.get(SYMBOL)
        held_qty = held.qty if held else 0
        leg_value = state.value(SYMBOL, self.leg_qty) if self.leg_qty else 0
        z = self.zscore()
        sells = []
        buys = []
        cash_left = state.cash

        # --- tactical leg exit: sell the whole leg in one order ---
        if self.leg_qty > 0 and not self.leg_exit_pending:
            held_bars = state.seq - self.leg_entry_bar if self.leg_entry_bar >= 0 else 0
            take_profit = leg_value * TP_DEN >= self.leg_cost * TP_NUM
            stop_loss = leg_value * TP_DEN <= self.leg_cost * SL_NUM
            if ((z is not None and z > Z_EXIT) or held_bars >= LEG_MAX_HOLD
                    or take_profit or stop_loss):
                self.n_leg_sell += 1
                sell_qty = self.leg_qty if self.leg_qty <= held_qty else held_qty
                sells.append({"side": "sell", "client_id": "lx%d" % self.n_leg_sell,
                              "symbol": SYMBOL, "qty": sell_qty,
                              "max_slippage_bps": MAX_SLIP_BPS})
                self.leg_exit_pending = True

        # --- tactical leg entry / top-up ---
        leg_buy = 0
        if z is not None and z < Z_ENTRY and not self.leg_exit_pending:
            if self.leg_qty == 0:
                if cash_left >= LEG_ENTRY:
                    leg_buy = LEG_ENTRY
            elif leg_value < LEG_CAP:
                if LEG_CAP - leg_value >= LEG_ADD and cash_left >= LEG_ADD:
                    leg_buy = LEG_ADD
        if leg_buy:
            self.n_leg_buy += 1
            buys.append({"side": "buy", "client_id": "l%d" % self.n_leg_buy,
                         "symbol": SYMBOL, "notional_quote_units": leg_buy,
                         "max_slippage_bps": MAX_SLIP_BPS})
            cash_left -= leg_buy

        # --- base: one $100 build buy per batch until $700 filled ---
        if self.base_spent < BASE_TARGET and cash_left >= BASE_STEP:
            self.n_build += 1
            buys.append({"side": "buy", "client_id": "b%d" % self.n_build,
                         "symbol": SYMBOL, "notional_quote_units": BASE_STEP,
                         "max_slippage_bps": MAX_SLIP_BPS})
            cash_left -= BASE_STEP

        # --- churn floor: only while the leg is flat ---
        if (self.leg_qty == 0 and not self.leg_exit_pending
                and self.filled_trades < TRADE_TARGET
                and not self.churn_sell_pending and not self.churn_buy_pending
                and self.filled_trades < pace_target(state.seq)
                and held_qty > 0):
            # Churn-sell qty from the hello scales (price_scale=5, qty_scale=8,
            # quote_scale=6): value_quote = qty * close / 10**(8+5-6), so
            # qty = sell_value * 10**7 // close. Same integer result as the
            # old expanded form, written in the derived scale directly.
            qty = CHURN_SELL_VALUE * 10 ** 7 // close
            if 0 < qty <= held_qty and state.value(SYMBOL, qty) >= BASE_STEP:
                self.n_churn_sell += 1
                sells.append({"side": "sell", "client_id": "cs%d" % self.n_churn_sell,
                              "symbol": SYMBOL, "qty": qty,
                              "max_slippage_bps": MAX_SLIP_BPS})
                self.churn_sell_pending = True

        # --- churn pair completion: buy $100 on the bar after the sell filled ---
        if self.churn_buy_pending and cash_left >= CHURN_BUY:
            self.n_churn_buy += 1
            buys.append({"side": "buy", "client_id": "cb%d" % self.n_churn_buy,
                         "symbol": SYMBOL, "notional_quote_units": CHURN_BUY,
                         "max_slippage_bps": MAX_SLIP_BPS})
            cash_left -= CHURN_BUY
            self.churn_buy_pending = False

        return sells + buys


BOT = Bot()


def on_batch(state, batch):
    return BOT.on_batch(state, batch)


makefun_bars.run(on_batch)
