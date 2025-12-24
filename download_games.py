import requests
import sys

def download_user_games(username, filename="my_games.pgn"):
    """
    Downloads all games (INCLUDING BULLET) for a Lichess user.
    """
    url = f"https://lichess.org/api/games/user/TycoTal"
    
    # Updated parameters to include BULLET
    params = {
        'max': 10000,         # Increased limit to grab more bullet games
        'perfType': 'bullet,blitz,rapid,classical', # ADDED 'bullet' here
        'clocks': 'true',     
        'evals': 'true',      
        'opening': 'true'     
    }
    
    headers = {
        'Accept': 'application/x-chess-pgn'
    }

    print(f"Connecting to Lichess for user: {username}...")
    print("Downloading Bullet, Blitz, Rapid, and Classical games...")
    
    try:
        with requests.get(url, params=params, headers=headers, stream=True) as r:
            r.raise_for_status()
            
            game_count = 0
            with open(filename, 'w', encoding='utf-8') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk.decode('utf-8'))
                        game_count += chunk.decode('utf-8').count('[Event')
            
        print(f"✅ Success! Downloaded approximately {game_count} games to '{filename}'.")
        
    except requests.exceptions.HTTPError as err:
        print(f"❌ HTTP Error: {err}")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    my_username = input("Enter your Lichess username: ")
    download_user_games(my_username)