import requests
import config

def validate_and_get_center():
    url = f"{config.AMAP_HOST}/place/text"
    params = {
        'key': config.AMAP_KEY,
        'keywords': config.CENTER_KEYWORD,
        'city': config.CENTER_CITY,
        'children': 1,
        'offset': 1,
        'page': 1,
        'extensions': 'all'
    }
    
    print(f"Testing API with keyword: {config.CENTER_KEYWORD}...")
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        if data['status'] == '1' and int(data['count']) > 0:
            poi = data['pois'][0]
            print(f"Success! Found: {poi['name']}")
            print(f"Location: {poi['location']}")
            print(f"Address: {poi['address']}")
            return poi['location']
        else:
            print(f"API Error: {data.get('info', 'Unknown Error')}")
            return None
            
    except Exception as e:
        print(f"Connection Failed: {e}")
        return None

if __name__ == "__main__":
    location = validate_and_get_center()
    if location:
        # Update config file roughly (actual update requires distinct step)
        print(f"\n[Action Required] Please update config.py with CENTER_LOCATION = '{location}'")
