[English](README.md) · **Türkçe**

![ANKA Guard — PyTorch ile sabit öğretmenli eğitim](assets/header-tr.svg)

[![Sürüm 0.1.1 alfa](assets/version-tr.svg)](../CHANGELOG.md)
[![Python 3.10 ve üzeri](assets/python.svg)](../pyproject.toml)
[![0.1.1 ile macOS üzerinde 78 test geçti](assets/tests-tr.svg)](#doğrulama)
[![0.1.1 adayı Tesla T4 testini geçti](assets/gpu-tr.svg)](../docs/VALIDATION.md)
[![Apache 2.0 lisansı](assets/license-tr.svg)](../LICENSE)

**Bir dil modeli, sentetik metinlerden öğrenmeyi sürdürürken insan metinlerinden edindiği dilsel özellikleri ne ölçüde koruyabilir?** ANKA Guard, standart çapraz entropi (CE) eğitimini, sabit bir öğretmen modelden yararlanarak CE ile ileri Kullback–Leibler (KL) düzenlileştirmesini birleştiren bir yaklaşımla karşılaştırmaya olanak sağlayan bir PyTorch eğitim adımı sunar.

[Hızlı başlangıç](#hızlı-başlangıç) · [Teknik kılavuz (EN)](../README.md) · [Örnekler](../examples) · [Doğrulama](#doğrulama) · [Bilge R1 (EN)](../docs/BILGE_R1.md) · [Araştırma ekibi](#araştırma-ekibi)

## ANKA-v3 nasıl çalışır?

Her nesilde öğrenci model, insan metinleriyle eğitilmiş aynı başlangıç modelinin (**M₀**) ağırlıklarıyla eğitime başlar. Önceki nesil, insanların yazdığı metinlerin ilk bölümünü okuyarak bir devam üretir. Metnin başlangıcı öğrenciye bağlam sağlar. ANKA deneyinde yalnızca modelin ürettiği devamlar eğitim hedefi olarak kullanılır.

![Çapraz entropi tüm geçerli sentetik hedeflere uygulanır. Sekiz dilimden birinde sabit öğretmenin tahminleri ileri KL yoluyla öğrenci modelin güncellenmesine katkı sağlar.](assets/training-tr.svg)

Öğrenci, çapraz entropi (CE) kaybını azaltarak sentetik metindeki bir sonraki birimi (*token*) tahmin etmeyi öğrenir. Seçilen konumlarda öğretmen ve öğrenci aynı bağlamı görür. İleri Kullback–Leibler (KL) ayrışımı, iki modelin sıradaki token için hesapladığı olasılık dağılımlarını karşılaştırır. Böylece öğrenci, öğretmenin diğer seçeneklere verdiği olasılıkları da dikkate alır.

## Hızlı başlangıç

Depoyu bilgisayarınıza indirdikten sonra ana klasörde şu komutları çalıştırın. Örnek, küçük bir Qwen2 modelini rastgele ağırlıklarla oluşturur ve CPU üzerinde çalışır. Önceden eğitilmiş model ağırlıkları indirmeniz gerekmez.

```bash
python -m pip install ".[hf]"
python examples/transformers_quickstart.py
```

### Kendi modelinizle kullanım

Öğrenci ve sabit öğretmen için ayrı model nesneleri ve ortak bir tokenizer kullanın. Her [eğitim örneğinde](../examples/transformers_quickstart.py) tokenların kaynağını işaretleyin. Hedefleri bir konum kaydırma işlemini kütüphane gerçekleştirir. Aşağıdaki örnekte bir güncellemede kullanılacak veri dilimleri `microbatches` listesinde toplanmıştır.

```python
import torch
from anka_guard import AnkaGuard

guard = AnkaGuard.from_preset("anka-v3", teacher=teacher, pad_token_id=pad_id)
optimizer = torch.optim.AdamW(student.parameters(), lr=guard.adjusted_lr(2e-5))

result = guard.train_step(
    student=student, optimizer=optimizer, microbatches=microbatches
)
print(result.ce_loss, result.weighted_kl_loss, result.teacher_calls)
```

ANKA-v3 ayarında `adjusted_lr` işlevi temel öğrenme hızını yarıya indirir. Bu örnekte `2e-5` değeri `1e-5` olur. KL katsayısı 0,25’tir. Sekiz mikro dilim varsa öğretmen için bunlardan biri eşit olasılıkla seçilir. Tek dilim varsa seçilme olasılığı 1/8’dir. Metin üretimini, nesillerin başlangıç ağırlıklarını, öğrenme hızı çizelgesini ve değerlendirmeyi kullanıcı belirler.

| Hedefin kaynağı | Referans modu | Deneysel hibrit mod |
| --- | --- | --- |
| Sentetik devam | CE ve seçilen dilimlerde KL | CE ve seçilen dilimlerde KL |
| İnsan yazımı devam | Kabul edilmez | Yalnızca CE |
| İstem veya dolgu | Kayıp hesabına katılmaz | Kayıp hesabına katılmaz |

[Hibrit eğitim örneği](../examples/hybrid_training.py) · [Öğretmen dilimi seçimi](../examples/teacher_sampling.py) · [Kayıttan devam etme (EN)](../README.md#checkpoint-integration)

## Doğrulama

| Sürüm | Ortam | Yapılan kontroller |
| --- | --- | --- |
| 0.1.1 | Intel macOS · CPU | İkişer süreçle yürütülen iki Gloo testi dâhil 78 testin tamamı geçti. |
| 0.1.1 adayı | Kaggle · Tesla T4 | Soldan dolgu testi geçti. Sekiz istemle yapılan kontrolde her kolun son ağırlıkları, 0.1.0 koşusundaki aynı kolla eşleşti. |
| 0.1.0 | Intel macOS · CPU | İki süreçli Gloo, Transformers entegrasyonu ve eski eğitim kayıtlarıyla uyumluluk dâhil 70 test geçti. |
| 0.1.0 | Kaggle · Tesla T4 | Temel kontroller geçti. İstemsiz soldan dolguda ayrı bir maskeleme uyarısı kaydedildi (`PASS_WITH_WARNING`). |
| 0.1.0.dev6 | Kaggle · Tesla T4 | Küçük modelde sayısal doğrulama yapıldı. Önceden eğitilmiş Qwen2.5-0.5B üzerinde her iki kolda ikişer FP32 güncellemesi gerçekleştirildi. |

[Doğrulama kaydı (EN)](../docs/VALIDATION.md) aday paketi ve önceki sürümleri kapsar. 0.1.1, dolgu konumunu hemen izleyen tokenı CE ve KL hesabından çıkarır. Bu testler paket davranışını denetler. Aşağıdaki Bilge deneyinde seçili kayıp işlevlerini özel bir eğitim döngüsünde kullandık. Çok süreçli NCCL eğitimini henüz doğrulamadık.

## Araştırma

**ANKA**, *Adaptif Nesil Koruma Algoritması* ifadesinin kısaltmasıdır. Araştırmada Qwen2.5-0.5B modeli ve Türkçe Wiki-40B metinleri kullanılarak iki eğitim zinciri on nesil boyunca karşılaştırılmıştır. İki zincir ilk nesilde aynı sentetik veriyle eğitilmiş, ardından her zincir bir sonraki nesil için kendi verisini üretmiştir. Bu nedenle ikinci nesilden itibaren gözlenen farklar hem eğitim yönteminin hem de önceki nesillerin ürettiği metinlerin etkisini yansıtır.

Yazılım testleri kütüphanenin beklenen işlemleri yaptığını denetler. Model çöküşünün ne ölçüde sınırlandığı, olgusal tercihlerin korunması ve yeni bilgi edinimi ayrı deneylerle değerlendirilmelidir.

### Bilge-9B aktarım deneyi

İki Tesla T4 üzerinde LoRA ile yürüttüğümüz eğitimde ANKA Guard 0.1.1 kullandık. Başlangıçta 18,90 olan doğrulama PPL’si üçüncü nesilde **Guard kolunda 28,92**, **Collapse kolunda 206,56** oldu. Guard kolunda üretilen 1.000 devam metninin 654’ünde ciddi tekrar gözlendi. Guard kolunda sabit öğretmenden ileri KL düzenlileştirmesi ile kontrol kolunun yarısı kadar öğrenme hızını birlikte kullandık.

[Bilge R1 uygulaması ve sonuçları (EN)](../docs/BILGE_R1.md) · [Araştırma Atlası](https://huggingface.co/spaces/enscanipek/anka-guard) · [Model koleksiyonu](https://huggingface.co/collections/enscanipek/anka-guard-model-collapse-mitigation) · [Built with Bilge](https://bilge.gov.tr/license)

## Araştırma ekibi

ANKA Guard, TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri Yarışması için hazırlanan ANKA projesi kapsamında geliştirilmiştir.

| Öğrenci araştırmacı | Projedeki temel sorumlulukları |
| --- | --- |
| **Enes K. Canipek** | Dil modellerinin geliştirilmesi ve ANKA deneylerinin yürütülmesi |
| **İdil Vera Eroğlu** | Model geliştirme sürecine ve ANKA deneylerinin yürütülmesine teknik katkı |
| **Musab Civan** | Model çöküşü ve sentetik veriyle eğitim üzerine literatür taramasına katkı |

Üç öğrenci de olgusal tercih testlerinde kendilerine ayrılan maddeleri kaynak metinlerle karşılaştırdı.

**Proje Danışmanı:** Nefize Nal

## Teşekkür

Deney tasarımı, olgusal tercih testlerinin puanlanması ve model karşılaştırmalarındaki istatistiksel belirsizliğin değerlendirilmesi konularında görüş ve önerilerini paylaşan Eskişehir Teknik Üniversitesinden **Dr. Öğr. Üyesi Nihal İnce**’ye teşekkür ederiz.

[Yazılıma atıf](../CITATION.cff) · [Sürüm geçmişi](../CHANGELOG.md) · [Apache 2.0 lisansı](../LICENSE)
