import kagglehub

# Download latest version
path = kagglehub.competition_download('mercedes-benz-greener-manufacturing')

print("Path to competition files:", path)