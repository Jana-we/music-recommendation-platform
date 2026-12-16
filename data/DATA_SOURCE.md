# Dataset source and attribution

**Dataset:** Spotify's Top 3000 Music Genres - Network (file: `relationship_matrix_3000_genres.csv`)

**Published by:** georgeggcoco on Kaggle

**Original idea / underlying work:** Glenn McDonald, *Every Noise at Once* (https://everynoise.com), a Spotify project that maps the music genre space. The Kaggle author states the dataset "was created based on the work done by Glenn McDonald".

**Link:** https://www.kaggle.com/datasets/georgeggcoco/closeness-of-music-genres
(Reconstructed from the dataset's mirror name `georgeggcoco_closeness_of_music_genres`. **Open it once to confirm it works and to copy the licence** before you submit.)

**Description (from the author):** a square grid of 3,000 music genres (rows and columns named by genre, ordered by popularity). The values are an abstract "distance": a small value means the genres are closely related, a big value means they are not related. Only half of the symmetric matrix is stored.

**Format:** CSV, 3,000 rows x 3,001 columns, about 41 MB.

**Used in this project:** `data/raw/relationship_matrix_3000_genres.csv` is an unmodified copy. Everything in `data/processed/` is derived from it by the notebook and by `scripts/build_dashboard_data.py`.

**Citation suggestion:** georgeggcoco. *Spotify's Top 3000 Music Genres - Network.* Kaggle. Based on Glenn McDonald, *Every Noise at Once*.
