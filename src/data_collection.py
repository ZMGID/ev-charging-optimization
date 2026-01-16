import requests
import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import requests
import pandas as pd
import config

def fetch_pois(center, radius, keywords, types=None, max_pages=50):
    """
    Fetch POIs from Amap API
    """
    url = f"{config.AMAP_HOST}/place/around"
    all_pois = []
    
    # Split keywords if there are many, but Amap supports multiple with '|'
    # It's safer to loop through individual keywords if we want more complete data,
    # but for this demo, single call string is fine if length OK.
    
    print(f"Fetching POIs near {center} with keywords: {keywords}")
    
    page = 1
    while page <= max_pages:
        params = {
            'key': config.AMAP_KEY,
            'location': center,
            'radius': radius,
            'keywords': keywords,
            'types': types,
            'offset': 20,
            'page': page,
            'extensions': 'base'
        }
        
        try:
            res = requests.get(url, params=params, timeout=10)
            res.raise_for_status()
            data = res.json()
            
            if data['status'] == '1':
                pois = data['pois']
                if not pois:
                    print(f"No more data at page {page}")
                    break
                
                for p in pois:
                    # Extract ID to help deduplication
                    # Extract lat, lon
                    loc = p['location'].split(',')
                    all_pois.append({
                        'id': p['id'],
                        'name': p['name'],
                        'type': p['type'],
                        'typecode': p['typecode'],
                        'address': p.get('address', ''),
                        'lon': float(loc[0]),
                        'lat': float(loc[1])
                    })
                
                print(f"Page {page}: Retrieved {len(pois)} POIs. Total so far: {len(all_pois)}")
                page += 1
                time.sleep(0.5) # Be nice to API
            else:
                print(f"API Error: {data.get('info')}")
                break
                
        except Exception as e:
            print(f"Network error: {e}")
            break
            
    return pd.DataFrame(all_pois)

def main():
    # Ensure dirs exist
    os.makedirs('data/raw', exist_ok=True)
    
    # 1. Fetch Demand POIs
    print("\n--- Fetching Demand POIs ---")
    df_demand = fetch_pois(
        config.CENTER_LOCATION, 
        config.SEARCH_RADIUS, 
        config.DEMAND_KEYWORDS,
        types=config.DEMAND_TYPES
    )
    if not df_demand.empty:
        # Deduplicate
        df_demand.drop_duplicates(subset=['id'], inplace=True)
        # Classify roughly
        df_demand['category'] = 'demand'
        df_demand.to_csv('data/raw/demand_pois.csv', index=False)
        print(f"Saved {len(df_demand)} demand POIs to data/raw/demand_pois.csv")
    else:
        print("Warning: No demand POIs found!")

    # 2. Fetch Candidate POIs
    print("\n--- Fetching Candidate POIs ---")
    df_candidate = fetch_pois(
        config.CENTER_LOCATION, 
        config.SEARCH_RADIUS, 
        config.CANDIDATE_KEYWORDS,
        types=config.CANDIDATE_TYPES
    )
    if not df_candidate.empty:
        df_candidate.drop_duplicates(subset=['id'], inplace=True)
        df_candidate['category'] = 'candidate'
        df_candidate.to_csv('data/raw/candidate_pois.csv', index=False)
        print(f"Saved {len(df_candidate)} candidate POIs to data/raw/candidate_pois.csv")
    else:
        print("Warning: No candidate POIs found!")

if __name__ == "__main__":
    main()
