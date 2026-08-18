import base64
import binascii

sps_b64 = "J00AM+dAPAET8s1AQEB8AAADABwAAAMDIMAAAZ8IAAJuj3//AoA="
sps_bytes = base64.b64decode(sps_b64)
print("SPS hex:", binascii.hexlify(sps_bytes).decode('ascii'))

# Bit reader for Exp-Golomb coded H.264 SPS
class BitReader:
    def __init__(self, data):
        self.data = data
        self.bit_pos = 0

    def read_bit(self):
        byte_pos = self.bit_pos // 8
        bit_idx = 7 - (self.bit_pos % 8)
        self.bit_pos += 1
        if byte_pos < len(self.data):
            return (self.data[byte_pos] >> bit_idx) & 1
        return 0

    def read_bits(self, n):
        val = 0
        for _ in range(n):
            val = (val << 1) | self.read_bit()
        return val

    def read_ue(self):
        leading_zeros = 0
        while self.read_bit() == 0 and self.bit_pos < len(self.data) * 8:
            leading_zeros += 1
        if leading_zeros == 0:
            return 0
        rest = self.read_bits(leading_zeros)
        return (1 << leading_zeros) - 1 + rest

    def read_se(self):
        ue = self.read_ue()
        if ue % 2 == 1:
            return (ue + 1) // 2
        else:
            return -(ue // 2)

# Remove emulation prevention bytes (0x00, 0x00, 0x03 -> 0x00, 0x00)
rbsp = []
i = 0
while i < len(sps_bytes):
    if i + 2 < len(sps_bytes) and sps_bytes[i] == 0 and sps_bytes[i+1] == 0 and sps_bytes[i+2] == 3:
        rbsp.append(sps_bytes[i])
        rbsp.append(sps_bytes[i+1])
        i += 3
    else:
        rbsp.append(sps_bytes[i])
        i += 1

br = BitReader(rbsp)
# Skip NAL header
nal_header = br.read_bits(8)
profile_idc = br.read_bits(8)
flags = br.read_bits(8)
level_idc = br.read_bits(8)
sps_id = br.read_ue()

if profile_idc in [100, 110, 122, 244, 44, 83, 86, 118, 128]:
    chroma_format_idc = br.read_ue()
    if chroma_format_idc == 3:
        separate_colour_plane_flag = br.read_bit()
    bit_depth_luma = br.read_ue() + 8
    bit_depth_chroma = br.read_ue() + 8
    qpprime_y_zero_transform_bypass_flag = br.read_bit()
    seq_scaling_matrix_present_flag = br.read_bit()
    if seq_scaling_matrix_present_flag:
        # skip scaling matrices
        pass

log2_max_frame_num_minus4 = br.read_ue()
pic_order_cnt_type = br.read_ue()
if pic_order_cnt_type == 0:
    log2_max_pic_order_cnt_lsb_minus4 = br.read_ue()
elif pic_order_cnt_type == 1:
    delta_pic_order_always_zero_flag = br.read_bit()
    offset_for_non_ref_pic = br.read_se()
    offset_for_top_to_bottom_field = br.read_se()
    num_ref_frames_in_pic_order_cnt_cycle = br.read_ue()
    for _ in range(num_ref_frames_in_pic_order_cnt_cycle):
        br.read_se()

max_num_ref_frames = br.read_ue()
gaps_in_frame_num_value_allowed_flag = br.read_bit()
pic_width_in_mbs_minus1 = br.read_ue()
pic_height_in_map_units_minus1 = br.read_ue()
frame_mbs_only_flag = br.read_bit()
if not frame_mbs_only_flag:
    mb_adaptive_frame_field_flag = br.read_bit()
direct_8x8_inference_flag = br.read_bit()
frame_cropping_flag = br.read_bit()

crop_left = crop_right = crop_top = crop_bottom = 0
if frame_cropping_flag:
    crop_left = br.read_ue()
    crop_right = br.read_ue()
    crop_top = br.read_ue()
    crop_bottom = br.read_ue()

width = (pic_width_in_mbs_minus1 + 1) * 16 - (crop_left + crop_right) * 2
height = (pic_height_in_map_units_minus1 + 1) * 16 - (crop_top + crop_bottom) * 2

print(f"\n--- H.264 SPS Decoded Video Stream Info ---")
print(f"Profile IDC: {profile_idc} (Level: {level_idc / 10:.1f})")
print(f"pic_width_in_mbs: {pic_width_in_mbs_minus1 + 1}")
print(f"pic_height_in_map_units: {pic_height_in_map_units_minus1 + 1}")
print(f"Frame cropping: L={crop_left}, R={crop_right}, T={crop_top}, B={crop_bottom}")
print(f"EXACT CAMERA ENCODED STREAM RESOLUTION: {width} x {height}")
