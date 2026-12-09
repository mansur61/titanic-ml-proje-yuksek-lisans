1. İlgili klasöre gir
cd /proje/klasoru


2. Sanal ortamı oluştur
python3 -m venv .venv


Ubuntu'da venv kurulu değilse:
sudo apt update
sudo apt install python3-venv -y


Ardından tekrar oluştur:
python3 -m venv .venv


3. Sanal ortamı aktif et
source .venv/bin/activate


Terminalin başında (.venv) görünüyorsa aktif olmuştur.
4. Projenin bağımlılıklarını yükle
Projede requirements.txt varsa:
pip install -r requirements.txt


5. Python uygulamasını başlat
Örneğin başlangıç dosyan main.py ise:
python main.py


6. Durdurmak ve çıkmak
- Uygulamayı durdurmak: Ctrl + C
- Sanal ortamdan çıkmak:
deactivate



Sonraki çalıştırmalarda
Tekrar .venv oluşturmana veya paketleri yüklemene gerek yok.
cd /proje/klasoru
source .venv/bin/activate
python main.py