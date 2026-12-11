/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
#ifndef AVCODEC_V4L2_REQUEST_HEVC_COMPAT_H
#define AVCODEC_V4L2_REQUEST_HEVC_COMPAT_H

#include <linux/videodev2.h>

/* From Linux v7.0 <linux/v4l2-controls.h> for older userspace headers. */
#ifndef V4L2_CID_STATELESS_HEVC_EXT_SPS_ST_RPS
#define V4L2_CID_STATELESS_HEVC_EXT_SPS_ST_RPS  (V4L2_CID_CODEC_STATELESS_BASE + 408)
#define V4L2_CID_STATELESS_HEVC_EXT_SPS_LT_RPS  (V4L2_CID_CODEC_STATELESS_BASE + 409)

#define V4L2_HEVC_EXT_SPS_LT_RPS_FLAG_USED_LT		0x1

struct v4l2_ctrl_hevc_ext_sps_st_rps {
	__u8	delta_idx_minus1;
	__u8	delta_rps_sign;
	__u8	num_negative_pics;
	__u8	num_positive_pics;
	__u32	used_by_curr_pic;
	__u32	use_delta_flag;
	__u16	abs_delta_rps_minus1;
	__u16	delta_poc_s0_minus1[16];
	__u16	delta_poc_s1_minus1[16];
	__u16	flags;
};

struct v4l2_ctrl_hevc_ext_sps_lt_rps {
	__u16	lt_ref_pic_poc_lsb_sps;
	__u16	flags;
};
#endif

#endif
