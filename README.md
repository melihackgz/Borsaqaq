# BIST Nicel Karar Destek ve Tarama Platformu

Eğitim ve karar destek amaçlı Borsa İstanbul teknik, bilanço ve risk yönetimi tarayıcısı.

## Kurulum ve Çalıştırma
Python **3.12** (sürümler bu ortamda test edilmiş ve sabitlenmiştir; numpy 2.5 Python ≥3.12 ister).
```bash
pip install -r requirements.txt
streamlit run app.py
```

### Opsiyonel veri kaynakları
`tradingview-ta` ve `tvdatafeed` zorunlu DEĞİLDİR; kurulu değilse uygulama Yahoo Finance / İş Yatırım ile çalışır.
```bash
pip install -r requirements-optional.txt
```

## Tedbirli (VBTS / Brüt Takas) Hisse Listesi
Liste **kullanıcı yönetimlidir** ve SQLite'ta (`journal.db`) saklanır; uygulama bu listeyi internetten çekmez.
Arayüzde *Gelişmiş Ayarlar* altından kaydedin. Liste hiç girilmediyse veya
`config.BANNED_LIST_STALE_DAYS` (varsayılan 3) günden eskiyse uyarı gösterilir.

## İşlem Günlüğü: Kısmi Satış ve Net K/Z
Alış/satışlar `fills` tablosunda tutulur. Kısmi satıştan sonra kalan lot açık sayılır; kapanışta K/Z,
ortalama maliyet yöntemiyle **komisyon + BSMV dahil net** hesaplanır (kayma varsayımı gerçekleşmiş K/Z'ye eklenmez,
çünkü gerçek satış fiyatını siz girersiniz).

## Sinyal, Rejim ve Plan Kuralları (Aşama 2)
- **Tek sinyal kaynağı:** `strategy/signals.py`. Canlı tarayıcı, arka plan görevi ve backtest swing koşullarını
  (trend, RSI, RVOL, günlük değişim bandı, üst fitil, tavan, **63 günlük endekse göre göreceli güç**) aynı
  vektörel fonksiyondan alır; eşikler `config.py`'dedir. Gün içi (15 dk) analiz bu kapsamın dışındadır
  (backtest günlük veriyle çalışır).
- **Piyasa rejimi (XU100 + genişlik):** XU100 günlük değişimi > %-1,2, XU100 ≥ EMA20 × 0,99 ve evrenin en az %40'ı
  kendi EMA50'sinin üzerinde olmalı. Canlı taramada son *tamamlanmış* güne göre hesaplanır; uygun değilse sonuçlar
  sinyal olarak listelenmez ve günlüğe ekleme kapanır (*Gelişmiş Ayarlar*'dan filtre kapatılabilir).
  XU100 verisi alınamazsa filtre uygulanmaz ve bu açıkça belirtilir.
- **Stop kırpılmaz, plan reddedilir:** destekten türeyen stop mesafesi swing'de 1,8 ATR, gün içinde 0,9 ATR'yi
  aşarsa plan reddedilir (lot = 0, `IsWide` rozeti görünür, günlüğe ekleme kapalı).
- **Düzeltilmemiş bölünme/bedelsiz tespiti:** tek günlük düşüş > %10,5 (BIST ±%10 fiyat marjının dışı) ise uyarı;
  seri başındaki ilk 5 işlem günü (halka arz) hariç. %11,7'den küçük düşüş üreten bedelsizler bu yöntemle ayırt edilemez.

## Backtest (Aşama 3)
Portföy düzeyinde çalışır (`backtest/engine.py`): en fazla 5 eş zamanlı pozisyon, işlem başına %1 risk (özkaynağa göre lot),
günlük özkaynak eğrisi. Sinyal (`strategy/signals.py`), plan (`strategy/planner.py`), lot (`risk/position.py`) ve
**çıkış kuralı** (`strategy/exits.py`) canlı tarayıcıyla aynı kaynaklardır:
- T1'de pozisyonun %33'ü satılır, stop girişe çekilir; T2'de kalan lot çıkar.
- T1 sonrası kapanış EMA20'nin altındaysa kalan lot çıkar.
- Zaman stopu: T1 alınmadıysa 5, alındıysa 15 iş günü (`config.py`: `EXIT_*`).
- Aynı mumda stop ve hedef birlikte görülürse stop önce işlenir; gap'li stop açılıştan, gap'li limit emri açılıştan dolar.

Raporlanan metrikler: toplam getiri, **CAGR**, **Max Drawdown (%)**, **günlük getiriden yıllıklandırılmış Sharpe**
(`risk_free_annual` varsayılan 0; TL'de bu Sharpe'ı olduğundan iyi gösterir, arayüzden faiz girilebilir).
Eski √N'li Sharpe/Sortino kaldırılmıştır.

Kıyaslar: (1) XU100 al-tut, (2) *rastgele giriş, aynı çıkış*: her gün sinyal veren hisse sayısı kadar hisse aynı likit
havuzdan rastgele seçilir (giriş adedi/zamanlaması, plan, lot ve çıkış aynı), varsayılan 100 simülasyon,
(3) işlem R'leri üzerinden bootstrap %95 güven aralığı (işlemlerin bağımsız olduğu varsayılır; aralıklar dar kalabilir).

**Sınırlılıklar (dürüst çerçeve):** evren güncel `hisseler.txt` listesidir, hayatta kalma yanlılığı önlenmiş DEĞİLDİR;
simülasyon walk-forward DEĞİLDİR (parametre optimizasyonu yapılmadığı için in-sample/out-of-sample yalnızca zaman
sıralı bölmedir); bilanço puanı look-ahead olmaması için simülasyona dahil edilmez; giriş sinyal günü kapanışından
varsayılır; gün içi sinyal test edilmez. `run_walk_forward_backtest` adı yalnızca geriye uyumluluk içindir.

## Birim Testleri
```bash
pytest -v
```

## Arka Plan Tarayıcısı (Cron / GitHub Actions)
```bash
python -m jobs.scheduled_scan
```
Kayıtlar `scan_snapshots` tablosuna yazılır ve arayüzde **🗂️ Arka Plan Tarama Kayıtları** sekmesinde görünür.
Kaydedilen skor, swing analizinin gerçek "Genel" skorudur.

## Bulut Dağıtımı & Kalıcı Depolama Notu
Streamlit Community Cloud gibi ortamlarda yerel disk geçicidir (`journal.db` yeniden başlatmalarda sıfırlanabilir). Kalıcı işlem günlüğü için `storage/repository.py` katmanını **Supabase (PostgreSQL)** veya **Turso (libSQL)** bağlantısına yönlendirmeniz önerilir.
