from pathlib import Path
import streamlit as st

st.set_page_config(layout="wide")
st.title("📂 Remote PLY File Explorer")

# 1. Define your remote root directory path here
# Can be an absolute path on your server (e.g., "/var/www/data" or "D:/models")
REMOTE_ROOT = Path(".").resolve()

# Create dummy folder if it doesn't exist for testing
REMOTE_ROOT.mkdir(exist_ok=True)

# 2. Maintain navigation state
if "current_dir" not in st.session_state:
  st.session_state.current_dir = REMOTE_ROOT


# Helper to safely change directory (prevent directory traversal exploits)
def change_dir(target_path):
  resolved_target = Path(target_path).resolve()
  if REMOTE_ROOT in resolved_target.parents or resolved_target == REMOTE_ROOT:
    st.session_state.current_dir = resolved_target
  else:
    st.error("Access Denied: Cannot navigate outside root directory.")


current = st.session_state.current_dir
relative_view_path = (
    "/" if current == REMOTE_ROOT else f"/{current.relative_to(REMOTE_ROOT)}"
)

st.write(f"**Current Remote Path:** `{relative_view_path}`")

# Back button to navigate up
if current != REMOTE_ROOT:
  if st.button("⬅️ Up one level"):
    change_dir(current.parent)
    st.rerun()

st.divider()

# 3. Read directory contents
try:
  items = sorted(list(current.iterdir()), key=lambda x: (x.is_file(), x.name))
except Exception as e:
  st.error(f"Error reading directory: {e}")
  items = []

# 4. Render Table/Grid of files
if not items:
  st.info("This folder is empty.")
else:
  for item in items:
    # We display directories and .ply files (you can remove the .ply filter if you want all files)
    if item.is_dir():
      col1, col2 = st.columns([8, 2])
      col1.markdown(f"📁 **{item.name}/**")
      if col2.button("Open", key=f"dir_{item.name}"):
        change_dir(item)
        st.rerun()

    elif item.is_file() and item.suffix.lower() == ".ply":
      col1, col2 = st.columns([8, 2])
      col1.markdown(f"📄 {item.name}")

      # Read file bytes lazily when the user clicks download
      with open(item, "rb") as f:
        col2.download_button(
            label="⬇️ Download",
            data=f,
            file_name=item.name,
            mime="application/octet-stream",
            key=f"file_{item.name}",
        )
