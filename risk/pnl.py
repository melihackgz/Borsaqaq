"""Kısmi satışları destekleyen, komisyon dahil net K/Z hesabı (ortalama maliyet yöntemi).

Hesap, `fills` tablosundaki gerçekleşmiş alış/satış kayıtlarından yapılır. Planlama aşamasındaki
kayma (slippage) varsayımı burada KULLANILMAZ: gerçek dolum fiyatı zaten kullanıcının girdiği fiyattır.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Optional

from exceptions import ValidationError


@dataclass(frozen=True)
class Fill:
    side: str          # "BUY" | "SELL"
    lot: int
    price: float
    commission: float  # TL (komisyon + BSMV)


@dataclass(frozen=True)
class PositionState:
    remaining_lot: int
    sold_lot: int
    realized_pnl: float            # Satılan lotlar için net (alış+satış komisyonu dahil)
    total_commission: float
    avg_exit_price: Optional[float]  # Satılan lotların ağırlıklı ortalama satış fiyatı (satış yoksa None)


def fill_commission(price: float, lot: int, commission_rate: float, bsmv_rate: float) -> float:
    """Tek yönlü işlem komisyonu: tutar × komisyon oranı × (1 + BSMV)."""
    return float(price) * int(lot) * float(commission_rate) * (1.0 + float(bsmv_rate))


def compute_position_state(fills: Iterable[Fill]) -> PositionState:
    """Fill'leri sırayla işler; satışta ortalama maliyet (alış komisyonu dahil) üzerinden K/Z üretir."""
    held = 0
    cost_total = 0.0          # Elde kalan lotların komisyon dahil toplam maliyeti
    realized = 0.0
    total_comm = 0.0
    sold_lot = 0
    sell_value = 0.0

    for f in fills:
        side = f.side.upper()
        if f.lot <= 0 or f.price <= 0:
            raise ValidationError("Lot ve fiyat 0'dan büyük olmalıdır.")
        total_comm += f.commission
        if side == "BUY":
            held += f.lot
            cost_total += f.lot * f.price + f.commission
        elif side == "SELL":
            if f.lot > held:
                raise ValidationError(f"Eldeki lot ({held}) kadar veya daha azı satılabilir; {f.lot} lot satılamaz.")
            avg_cost = cost_total / held
            realized += (f.lot * f.price - f.commission) - avg_cost * f.lot
            cost_total -= avg_cost * f.lot
            held -= f.lot
            sold_lot += f.lot
            sell_value += f.lot * f.price
        else:
            raise ValidationError(f"Bilinmeyen işlem yönü: {f.side}")

    return PositionState(
        remaining_lot=held,
        sold_lot=sold_lot,
        realized_pnl=round(realized, 2),
        total_commission=round(total_comm, 2),
        avg_exit_price=round(sell_value / sold_lot, 4) if sold_lot else None,
    )
