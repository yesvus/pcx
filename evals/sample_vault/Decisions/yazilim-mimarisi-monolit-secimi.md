---
type: decision
created: 2026-02-08
updated: 2026-03-11
status: active
sensitivity: private
tags: [mimari, yazilim, karar, ekip]
---

# Yazılım Mimarisi: Modüler Monolit Seçimi

Yeni kurgusal ürün geliştirilirken mikroservis yerine modüler monolit mimarisi ile başlama kararının gerekçeleri.

## Bağlam ve Ekip Büyüklüğü

Beş kişilik küçük bir mühendislik ekibiyle dağıtık servis sınırları kurmak erken aşamada yüksek operasyonel yük getiriyor. Tek bir dağıtım birimi ve net modül arayüzleri geliştirme hızını artırıyor.

## Mikroservis Maliyetleri

- Her servis için ayrı CI/CD hattı, izleme panosu ve ağ hata yönetimi gerekiyor.
- Servisler arası dağıtık işlemler ve veri tutarlılığı hata ayıklamayı zorlaştırıyor.
- Geçiş gerektiğinde net tanımlı alan sınırları sayesinde modüller ayrı servislere kolayca ayrılabilir.

## İzleme ve Veritabanı İlişkisi

Tekil veritabanı şemasında güvenli geçişler için [[zero-downtime-migrations]], alarm kuralları için [[observability-alerting-rules]] notları esas alınacak.

#mimari #monolit #karar
