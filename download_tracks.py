import requests
import os
import time

os.makedirs('static/tracks', exist_ok=True)

tracks = {
    'australia': 'https://upload.wikimedia.org/wikipedia/commons/thumb/0/0e/Albert_Park_Circuit_2021.svg/300px-Albert_Park_Circuit_2021.svg.png',
    'china': 'https://upload.wikimedia.org/wikipedia/commons/thumb/8/80/Shanghai_International_Circuit.svg/300px-Shanghai_International_Circuit.svg.png',
    'japan': 'https://upload.wikimedia.org/wikipedia/commons/thumb/4/4b/Suzuka_circuit_map.svg/300px-Suzuka_circuit_map.svg.png',
    'miami': 'https://upload.wikimedia.org/wikipedia/commons/thumb/2/27/Miami_International_Autodrome_circuit_map.svg/300px-Miami_International_Autodrome_circuit_map.svg.png',
    'canada': 'https://upload.wikimedia.org/wikipedia/commons/thumb/b/b4/Circuit_Gilles_Villeneuve.svg/300px-Circuit_Gilles_Villeneuve.svg.png',
    'monaco': 'https://upload.wikimedia.org/wikipedia/commons/thumb/8/8e/Monaco_Circuit_2022.svg/300px-Monaco_Circuit_2022.svg.png',
    'spain': 'https://upload.wikimedia.org/wikipedia/commons/thumb/6/6e/Circuit_de_Barcelona-Catalunya_2023.svg/300px-Circuit_de_Barcelona-Catalunya_2023.svg.png',
    'austria': 'https://upload.wikimedia.org/wikipedia/commons/thumb/b/b5/Red_Bull_Ring_2023.svg/300px-Red_Bull_Ring_2023.svg.png',
    'britain': 'https://upload.wikimedia.org/wikipedia/commons/thumb/9/9e/Silverstone_Circuit_2020.svg/300px-Silverstone_Circuit_2020.svg.png',
    'belgium': 'https://upload.wikimedia.org/wikipedia/commons/thumb/1/1c/Circuit_de_Spa-Francorchamps_2023.svg/300px-Circuit_de_Spa-Francorchamps_2023.svg.png',
    'hungary': 'https://upload.wikimedia.org/wikipedia/commons/thumb/9/96/Hungaroring.svg/300px-Hungaroring.svg.png',
    'netherlands': 'https://upload.wikimedia.org/wikipedia/commons/thumb/8/8a/Zandvoort_2022.svg/300px-Zandvoort_2022.svg.png',
    'italy': 'https://upload.wikimedia.org/wikipedia/commons/thumb/2/27/Monza_track_map_2000.svg/300px-Monza_track_map_2000.svg.png',
    'azerbaijan': 'https://upload.wikimedia.org/wikipedia/commons/thumb/1/17/Baku_City_Circuit_2023.svg/300px-Baku_City_Circuit_2023.svg.png',
    'singapore': 'https://upload.wikimedia.org/wikipedia/commons/thumb/a/a2/Marina_Bay_Circuit_2023.svg/300px-Marina_Bay_Circuit_2023.svg.png',
    'usa': 'https://upload.wikimedia.org/wikipedia/commons/thumb/7/7c/Austin_circuit_2022.svg/300px-Austin_circuit_2022.svg.png',
    'mexico': 'https://upload.wikimedia.org/wikipedia/commons/thumb/3/31/Aut%C3%B3dromo_Hermanos_Rodr%C3%ADguez_2015.svg/300px-Aut%C3%B3dromo_Hermanos_Rodr%C3%ADguez_2015.svg.png',
    'brazil': 'https://upload.wikimedia.org/wikipedia/commons/thumb/b/b5/Aut%C3%B3dromo_Jos%C3%A9_Carlos_Pace_2023.svg/300px-Aut%C3%B3dromo_Jos%C3%A9_Carlos_Pace_2023.svg.png',
    'lasvegas': 'https://upload.wikimedia.org/wikipedia/commons/thumb/6/62/Las_Vegas_Street_Circuit_2023.svg/300px-Las_Vegas_Street_Circuit_2023.svg.png',
    'qatar': 'https://upload.wikimedia.org/wikipedia/commons/thumb/8/8c/Lusail_International_Circuit_2023.svg/300px-Lusail_International_Circuit_2023.svg.png',
    'abudhabi': 'https://upload.wikimedia.org/wikipedia/commons/thumb/0/0a/Yas_Marina_Circuit_2023.svg/300px-Yas_Marina_Circuit_2023.svg.png',
}

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    'Accept': 'image/png,image/*',
}

for name, url in tracks.items():
    try:
        r = requests.get(url, headers=headers, timeout=15)
        if r.status_code == 200:
            with open(f'static/tracks/{name}.png', 'wb') as f:
                f.write(r.content)
            print(f'Downloaded {name}')
        else:
            print(f'Failed {name}: {r.status_code}')
        time.sleep(2)
    except Exception as e:
        print(f'Error {name}: {e}')

print('Done!')