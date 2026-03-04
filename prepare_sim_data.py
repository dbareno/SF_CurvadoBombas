import os
import shutil

def prepare_simulation_data(source_dir, target_base_dir, lote_name):
    target_dir = os.path.join(target_base_dir, lote_name)
    
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        print(f"Created directory: {target_dir}")
    
    # Get all .jpg files and sort them cronologically by name
    files = [f for f in os.listdir(source_dir) if f.endswith('.jpg')]
    files.sort()
    
    if len(files) % 3 != 0:
        print(f"Warning: Number of images ({len(files)}) is not a multiple of 3. Proceeding with available sets.")
    
    suffixes = ["CAM_IZQ", "CAM_CEN", "CAM_DER"]
    
    num_sets = len(files) // 3
    for i in range(num_sets):
        prefix = f"{i+1:02d}"
        for j in range(3):
            original_file = files[i*3 + j]
            suffix = suffixes[j]
            new_filename = f"{prefix}_{suffix}.jpg"
            
            src_path = os.path.join(source_dir, original_file)
            dst_path = os.path.join(target_dir, new_filename)
            
            shutil.copy2(src_path, dst_path)
    
    print(f"Successfully processed {num_sets} sets of images to {target_dir}")

if __name__ == "__main__":
    SOURCE = r"c:\Users\smartapps\Documents\GitHub\SF_CurvadoBombas\logs\captures"
    TARGET_BASE = r"c:\Users\smartapps\Documents\GitHub\SF_CurvadoBombas\logs\sim_data"
    LOTE = "Lote_Bombas_20260303"
    
    prepare_simulation_data(SOURCE, TARGET_BASE, LOTE)
