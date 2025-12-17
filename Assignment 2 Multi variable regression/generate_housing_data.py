import numpy as np
import pandas as pd

# Function to generate realistic housing data
def generate_housing_data(num_samples=300):
    np.random.seed(42)  # For reproducibility
    
    # Define realistic ranges based on existing data
    data = []
    
    for _ in range(num_samples):
        # Generate realistic values
        area_sqft = np.random.randint(800, 3500)
        
        # Bedrooms based on area
        if area_sqft < 1200:
            bedrooms = np.random.choice([1, 2])
        elif area_sqft < 2000:
            bedrooms = np.random.choice([2, 3])
        elif area_sqft < 2800:
            bedrooms = np.random.choice([3, 4])
        else:
            bedrooms = np.random.choice([4, 5, 6])
        
        # Bathrooms based on bedrooms
        bathrooms = min(bedrooms, np.random.randint(1, bedrooms + 2))
        
        # Age of house
        age_years = np.random.randint(0, 30)
        
        # Location score (higher for newer houses and better areas)
        base_score = np.random.randint(50, 85)
        location_score = min(100, base_score + (30 - age_years) // 3 + np.random.randint(-5, 10))
        
        # Calculate price based on features with some randomness
        base_price = (
            area_sqft * 150 +  # $150 per sqft
            bedrooms * 25000 +
            bathrooms * 15000 -
            age_years * 2000 +
            location_score * 3000
        )
        
        # Add some randomness and ensure minimum price
        price = max(100000, int(base_price * (0.9 + np.random.random() * 0.2)))
        
        data.append([area_sqft, bedrooms, bathrooms, age_years, location_score, price])
    
    return data

# Generate additional data
additional_data = generate_housing_data(300)

# Read existing data
existing_data = pd.read_csv('housing_dataset.csv')

# Convert new data to DataFrame
new_data = pd.DataFrame(additional_data, columns=existing_data.columns)

# Combine and save
combined_data = pd.concat([existing_data, new_data], ignore_index=True)
combined_data.to_csv('housing_dataset.csv', index=False)

print(f"Added 300 new rows. Total rows: {len(combined_data)}")
print("Housing dataset successfully expanded!")
