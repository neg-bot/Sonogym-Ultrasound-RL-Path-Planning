from spinal_surgery.lab.sensors.ultrasound.label_img_slicer import LabelImgSlicer
from spinal_surgery.lab.sensors.ultrasound.simulate_US_conv import USSimulatorConv
from spinal_surgery.lab.sensors.ultrasound.simulate_US_network import USSimulatorNetwork

import numpy as np
import torch
from matplotlib import pyplot as plt


class USSlicer(LabelImgSlicer):
    """
    USSlicer

    Outputs (after calling slice_US):
      - self.us_img_tensor: ultrasound intensity image (grayscale or model output)
      - self.us_label_rgb_tensor: RGB semantic visualization of the (convex) label map slice
                                 (THIS is what your supervisor wants)
    """
    def build_label_rgb_from_current_slice(self):
        """
        Build RGB visualization from current label slice.
        Does NOT affect training.
        """

        # label_img_tensor shape in your code: (B, W, H, E)
        # We take first slice in E dimension
        label_hw = self.label_img_tensor[:, :, :, 0]

        # convert to (B, H, W)
        label_hw = label_hw.permute(0, 2, 1).contiguous()

        # convert label IDs to RGB
        self.us_label_rgb_tensor = self.label_to_rgb(label_hw)
    def __init__(
        self,
        us_cfg,
        label_maps,
        ct_maps,
        if_use_ct,
        human_list,
        num_envs,
        x_z_range,
        init_x_z_x_angle,
        device,
        label_convert_map,
        img_size,
        img_res,
        img_thickness=1,
        roll_adj=0.0,
        label_res=0.0015,
        max_distance=0.03,  # [m]
        body_label=120,
        height=0.13,
        height_img=0.133,
        visualize=True,
        plane_axes={"h": [0, 0, 1], "w": [1, 0, 0]},
        sim_mode="conv",
        us_generative_cfg=None,
        # --- NEW: semantic RGB settings ---
        enable_label_rgb=True,
        palette_size=256,
        palette_seed=0,
    ):
        # ------------------------------------------------------------
        # FIX: Never allow a boolean to overwrite the visualize() method.
        # ------------------------------------------------------------
        self.enable_visualization = bool(visualize)

        # ------------------------------------------------------------
        # prevent base class from overwriting self.visualize
        # ------------------------------------------------------------
        super().__init__(
            label_maps,
            ct_maps,
            human_list,
            num_envs,
            x_z_range,
            init_x_z_x_angle,
            device,
            label_convert_map,
            img_size,
            img_res,
            img_thickness,
            roll_adj,
            label_res,
            max_distance,
            body_label,
            height,
            height_img,
            False,  # do not pass visualize bool into base if it shadows visualize()
            plane_axes,
        )

        # ------------------------------
        # Ultrasound simulation settings
        # ------------------------------
        self.sim_mode = sim_mode
        self.probe_type = "convex"
        self.max_depth = 0.16          # meters (deeper view)
        self.fan_angle_deg = 80.0      # degrees

        if self.sim_mode == "conv":
            self.us_sim = USSimulatorConv(us_cfg, device=device)
        elif self.sim_mode == "net":
            self.us_sim = USSimulatorNetwork(us_generative_cfg, device=device)
            self.e_down = us_generative_cfg["elevation_downsample"]
        elif self.sim_mode == "both":
            self.us_sim_net = USSimulatorNetwork(us_generative_cfg, device=device)
            self.us_sim = USSimulatorConv(us_cfg, device=device)
            self.e_down = us_generative_cfg["elevation_downsample"]

        self.us_cfg = us_cfg
        self.if_use_ct = if_use_ct

        # Apply label conversion map into volumes
        for i in range(self.n_human_types):
            for key, value in label_convert_map.items():
                self.label_maps[i][self.label_maps[i] == key] = value

        # ---------------------------------
        # NEW: RGB semantic label rendering
        # ---------------------------------
        self.enable_label_rgb = bool(enable_label_rgb)
        # Fixed palette (medical / semantic colors)
        self._palette = self.build_medical_palette()  # (256, 3), float32 in [0,1]
        # Will be populated in slice_US:
        self.us_label_rgb_tensor = None  # (B, H, W, 3), float32 in [0,1]

        # construct random maps
        self.construct_T_maps()
        self.construct_Vl_maps()

        # construct images
        self.T0_img_tensor = torch.zeros(
            (self.num_envs, self.img_size[0], self.img_size[1]),
            dtype=torch.float32,
            device=self.device,
        )
        self.T1_img_tensor = torch.zeros(
            (self.num_envs, self.img_size[0], self.img_size[1]),
            dtype=torch.float32,
            device=self.device,
        )
        self.T0_T1_img_tensor = torch.zeros(
            (self.num_envs, self.img_size[0], self.img_size[1], 2),
            dtype=torch.float32,
            device=self.device,
        )
        self.Vl_img_tensor = torch.zeros(
            (
                self.num_envs,
                self.us_cfg["large_scale_resolution"],
                self.us_cfg["large_scale_resolution"],
            ),
            dtype=torch.float32,
            device=self.device,
        )

    # ---------------------------------------------------------------------
    # NEW: palette and label->RGB
    # ---------------------------------------------------------------------
    @staticmethod
    def _build_palette(size: int, seed: int) -> torch.Tensor:
        """
        Build a deterministic palette: (size, 3), float32 in [0,1].
        Label 0 is always black.
        """
        rng = np.random.default_rng(seed)
        pal = rng.uniform(low=0.2, high=1.0, size=(size, 3)).astype(np.float32)
        pal[0] = 0.0
        return torch.from_numpy(pal)
    def build_medical_palette(self) -> torch.Tensor:
        """
        Fixed organ colors.
        IMPORTANT: adjust label IDs to your dataset.
        Returns (256,3) float32 in [0,1].
        """
        palette = torch.zeros((256, 3), dtype=torch.float32, device=self.device)

        # background
        palette[0] = torch.tensor([0.0, 0.0, 0.0], device=self.device)

        # Example mapping (CHANGE these IDs!)
        #palette[1] = torch.tensor([1.0, 0.0, 0.0], device=self.device)  # kidney = red
        #palette[15] = torch.tensor([1.0, 0.0, 0.0], device=self.device)  # kidney = red
        #palette[2] = torch.tensor([0.0, 1.0, 0.0], device=self.device)  # liver = green
        #palette[3] = torch.tensor([0.0, 0.0, 1.0], device=self.device)  # spleen = blue
        #palette[4] = torch.tensor([1.0, 1.0, 0.0], device=self.device)  # spine = yellow
        #palette[5] = torch.tensor([1.0, 0.0, 1.0], device=self.device)  # lung = magenta
        #palette[0] = torch.tensor([0.0, 0.0, 0.0], device=self.device)      # background
        palette[2]  = torch.tensor([1.0, 1.0, 0.0], device=self.device)  # yellow
        palette[6]  = torch.tensor([1.0, 0.6, 0.3], device=self.device)  # orange
        palette[8]  = torch.tensor([0.0, 1.0, 1.0], device=self.device)  # cyan
        palette[12] = torch.tensor([0.0, 1.0, 0.0], device=self.device)  # green
        palette[13] = torch.tensor([1.0, 0.0, 0.0], device=self.device)  # red
        palette[15] = torch.tensor([0.0, 0.0, 0.6], device=self.device)  # dark blue
        
        return palette
    def label_to_rgb(self, labels_hw: torch.Tensor) -> torch.Tensor:
        """
        labels_hw: (B, H, W), integer labels
        returns:   (B, H, W, 3), float32 in [0,1]
        """
        # clamp to palette range
        labels_hw = labels_hw.long().clamp_(0, 255)
        return self._palette[labels_hw]

    # -------------------- your code continues unchanged --------------------

    def construct_T_maps(self):
        self.env_to_human_inds = (
            torch.arange(self.num_envs, device=self.device) % self.n_human_types
        )
        self.env_to_human_inds_aug = self.env_to_human_inds.reshape((-1, 1)).repeat(
            1, self.img_size[0] * self.img_size[1] * self.img_thickness
        )

        self.T_rand_frame_poses = []
        x_z_range_tensor = torch.tensor(self.x_z_range, device=self.device)
        xz_middle = x_z_range_tensor.mean(dim=0)[0:2]
        for i in range(self.n_human_types):
            T_rand_frame_pos = torch.zeros((3,), device=self.device)
            y_mid = self.surface_map_list[i][
                xz_middle[0].int(), xz_middle[1].int()
            ].item()
            T_rand_frame_pos[[0, 2]] = x_z_range_tensor[0, 0:2] * self.label_res
            T_rand_frame_pos[1] = y_mid * self.label_res
            T_rand_frame_pos -= max(self.img_real_size) * 0.5
            self.T_rand_frame_poses.append(T_rand_frame_pos)

        self.T_rand_frame_poses = torch.stack(self.T_rand_frame_poses, dim=0)
        self.T_rand_frame_poses_aug = self.T_rand_frame_poses[self.env_to_human_inds, :]
        self.T_rand_frame_poses_aug = self.T_rand_frame_poses_aug.reshape((-1, 1, 3))

        size_xz = (
            (x_z_range_tensor[1, 0:2] - x_z_range_tensor[0, 0:2])
            * self.label_res
            / self.img_res
        )
        size_xz += max(self.img_size)
        size_xz = size_xz.int()
        size_y = 2 * max(self.img_size)

        self.T0_map_mu = torch.zeros(
            (self.n_human_types, size_xz[0], size_y, size_xz[1]), device=self.device
        )
        self.T0_map_s = torch.ones(
            (self.n_human_types, size_xz[0], size_y, size_xz[1]), device=self.device
        )
        self.T0_map = torch.normal(self.T0_map_mu, self.T0_map_s)
        self.T1_map = torch.normal(self.T0_map_mu, self.T0_map_s)
        self.T0_T1_map = torch.randn(
            (self.n_human_types, size_xz[0], size_y, size_xz[1], 2), device=self.device
        )

        self.rand_coords_min = torch.zeros(
            (
                self.num_envs,
                self.img_size[0] * self.img_size[1] * self.img_thickness,
                3,
            ),
            device=self.device,
        )
        self.rand_coords_max = (
            torch.tensor(self.T0_T1_map[0].shape[:-1], device=self.device).repeat(
                self.num_envs,
                self.img_size[0] * self.img_size[1] * self.img_thickness,
                1,
            )
            - 1
        )

    def construct_Vl_maps(self):
        l_img_size = self.us_cfg["large_scale_resolution"]
        self.env_to_human_inds_Vl = self.env_to_human_inds.reshape((-1, 1)).repeat(
            1, l_img_size * l_img_size * l_img_size
        )

        l_arange = torch.arange(l_img_size, device=self.device)
        self.l_x_grid, self.l_z_grid, self.l_y_grid = torch.meshgrid(
            l_arange - l_img_size // 2, l_arange, l_arange - l_img_size // 2
        )
        self.l_img_coords = (
            torch.stack([self.l_x_grid, self.l_y_grid, self.l_z_grid], dim=-1)
            .reshape((-1, 3))
            .float()
            * self.label_res
        )

        self.Vl_rand_frame_poses = []
        x_z_range_tensor = torch.tensor(self.x_z_range, device=self.device)
        xz_middle = x_z_range_tensor.mean(dim=0)[0:2]
        for i in range(self.n_human_types):
            Vl_rand_frame_pos = torch.zeros((3,), device=self.device)
            y_mid = self.surface_map_list[i][
                xz_middle[0].int(), xz_middle[1].int()
            ].item()
            Vl_rand_frame_pos[[0, 2]] = x_z_range_tensor[0, 0:2] * self.label_res
            Vl_rand_frame_pos[1] = y_mid * self.label_res
            Vl_rand_frame_pos -= l_img_size * self.label_res
            self.Vl_rand_frame_poses.append(Vl_rand_frame_pos)

        self.Vl_rand_frame_poses = torch.stack(self.Vl_rand_frame_poses, dim=0)
        self.Vl_rand_frame_poses_aug = self.Vl_rand_frame_poses[self.env_to_human_inds, :]
        self.Vl_rand_frame_poses_aug = self.Vl_rand_frame_poses_aug.reshape((-1, 1, 3))

        l_size_xyz = torch.zeros((3,), device=self.device)
        l_size_xyz[[0, 2]] = x_z_range_tensor[1, 0:2] - x_z_range_tensor[0, 0:2]
        l_size_xyz[1] = l_img_size
        l_size_xyz = (l_size_xyz + 2 * l_img_size).int()

        self.Vl_mu = torch.zeros(
            (self.n_human_types, l_size_xyz[0], l_size_xyz[1], l_size_xyz[2]),
            device=self.device,
        )
        self.Vl_s = torch.ones(
            (self.n_human_types, l_size_xyz[0], l_size_xyz[1], l_size_xyz[2]),
            device=self.device,
        )
        self.Vl_map = torch.normal(self.Vl_mu, self.Vl_s)

        self.Vl_coords_min = torch.zeros(
            (self.num_envs, self.l_img_coords.shape[0], 3), device=self.device
        )
        self.Vl_coords_max = (
            torch.tensor(self.Vl_map[0].shape, device=self.device).repeat(
                self.num_envs, self.l_img_coords.shape[0], 1
            )
            - 1
        )

    def slice_rand_maps(
        self, world_to_human_pos, world_to_human_quat, world_to_ee_pos, world_to_ee_quat
    ):
        l_img_size = self.us_cfg["large_scale_resolution"]
        self.human_img_l_coords = self.get_human_img_coords(
            self.l_img_coords,
            world_to_human_pos,
            world_to_human_quat,
            world_to_ee_pos,
            world_to_ee_quat,
        )

        self.rand_frame_img_coords = (
            self.human_img_coords * self.label_res - self.T_rand_frame_poses_aug
        )
        self.rand_frame_img_coords = self.rand_frame_img_coords / self.img_res
        self.rand_frame_img_coords = torch.clamp(
            self.rand_frame_img_coords, self.rand_coords_min, max=self.rand_coords_max
        )

        self.Vl_frame_img_coords = (
            self.human_img_l_coords * self.label_res - self.Vl_rand_frame_poses_aug
        )
        self.Vl_frame_img_coords = self.Vl_frame_img_coords / self.label_res
        self.Vl_frame_img_coords = torch.clamp(
            self.Vl_frame_img_coords, self.Vl_coords_min, max=self.Vl_coords_max
        )

        self.T0_T1_img_tensor = self.T0_T1_map[
            self.env_to_human_inds_aug,
            self.rand_frame_img_coords[:, :, 0].int(),
            self.rand_frame_img_coords[:, :, 1].int(),
            self.rand_frame_img_coords[:, :, 2].int(),
            :,
        ].reshape((-1, self.img_size[0], self.img_size[1], self.img_thickness, 2))

        self.Vl_img_tensor = self.Vl_map[
            self.env_to_human_inds_Vl,
            self.Vl_frame_img_coords[:, :, 0].int(),
            self.Vl_frame_img_coords[:, :, 1].int(),
            self.Vl_frame_img_coords[:, :, 2].int(),
        ].reshape((-1, l_img_size, l_img_size, l_img_size))

    def slice_US(
        self, world_to_human_pos, world_to_human_quat, world_to_ee_pos, world_to_ee_quat
    ):
        # 1) Always slice label/ct first (convex sector, mask etc)
        self.slice_label_img(
            world_to_human_pos, world_to_human_quat, world_to_ee_pos, world_to_ee_quat
        )
        
        print("Unique label IDs:", torch.unique(self.label_img_tensor))

        # 2) Build RGB semantic label visualization (supervisor request)
        if self.enable_label_rgb:
            # label_img_tensor is (B, W, H, E). Convert to (B, H, W)
            label_hw = self.label_img_tensor[:, :, :, 0].permute(0, 2, 1).contiguous()
            self.us_label_rgb_tensor = self.label_to_rgb(label_hw)  # (B,H,W,3), float in [0,1]

        # 3) Ultrasound simulation (keep your original logic)
        if self.sim_mode == "conv" or self.sim_mode == "both":
            self.slice_rand_maps(
                world_to_human_pos,
                world_to_human_quat,
                world_to_ee_pos,
                world_to_ee_quat,
            )
            label_img_tensor = self.label_img_tensor.permute(0, 3, 2, 1).reshape(
                (-1, self.img_size[1], self.img_size[0])
            )
            T0_img_tensor = (
                self.T0_T1_img_tensor[:, :, :, :, 0]
                .permute(0, 3, 2, 1)
                .reshape((-1, self.img_size[1], self.img_size[0]))
            )
            T1_img_tensor = (
                self.T0_T1_img_tensor[:, :, :, :, 1]
                .permute(0, 3, 2, 1)
                .reshape((-1, self.img_size[1], self.img_size[0]))
            )
            l_img_size = self.us_cfg["large_scale_resolution"]
            Vl_img_tensor = self.Vl_img_tensor.permute(0, 3, 2, 1).reshape(
                (-1, l_img_size, l_img_size)
            )
            ct_img_tensor = self.ct_img_tensor.permute(0, 3, 2, 1).reshape(
                (-1, self.img_size[1], self.img_size[0])
            )

            self.us_img_tensor = self.us_sim.simulate_US_image_given_rand_map(
                label_img_tensor,
                T0_img_tensor,
                T1_img_tensor,
                Vl_img_tensor,
                False,
                self.if_use_ct,
                ct_img_tensor,
            )

        elif self.sim_mode == "net":
            ct_img_tensor = self.ct_img_tensor.permute(0, 3, 1, 2)
            if ct_img_tensor.shape[1] > 1:
                ct_img_tensor = ct_img_tensor[:, :: self.e_down, :, :].reshape(
                    (-1, self.img_size[0], self.img_size[1])
                )
            else:
                ct_img_tensor = ct_img_tensor.reshape((-1, self.img_size[0], self.img_size[1]))

            self.us_img_tensor = self.us_sim.simulate_US_image(
                ct_img_tensor.unsqueeze(1)
            ).permute((0, 1, 3, 2))

        # 4) Ensure output is (B, H, W, C) for us_img_tensor (simulation output)
        self.us_img_tensor = self.us_img_tensor.reshape(
            (self.num_envs, -1, self.img_size[1], self.img_size[0])
        ).permute(0, 2, 3, 1)

        if self.sim_mode == "both":
            ct_img_tensor = self.ct_img_tensor.permute(0, 3, 1, 2)
            if ct_img_tensor.shape[1] > 1:
                ct_img_tensor = ct_img_tensor[:, :: self.e_down, :, :].reshape(
                    (-1, self.img_size[0], self.img_size[1])
                )
            else:
                ct_img_tensor = ct_img_tensor.reshape((-1, self.img_size[0], self.img_size[1]))

            self.us_net_img_tensor = self.us_sim_net.simulate_US_image(
                ct_img_tensor.unsqueeze(1)
            ).permute((0, 1, 3, 2))
            self.us_net_img_tensor = self.us_net_img_tensor.reshape(
                (self.num_envs, -1, self.img_size[1], self.img_size[0])
            ).permute(0, 2, 3, 1)

    def visualize(self, key, first_n=10):
        if not self.enable_visualization:
            return

        super().visualize(key, first_n)

        first_n = min(first_n, self.num_envs)

        if key == "US":
            # Visualize ultrasound simulation output (grayscale)
            if self.us_img_tensor.shape[-1] == 1:
                combined_US_img = (
                    self.us_img_tensor[:first_n, :, :, 0]
                    .permute(0, 2, 1)
                    .reshape((-1, self.img_size[1]))
                )
                img_np = combined_US_img.cpu().numpy()
                plt.figure(3, figsize=(first_n * 2, 3))
                plt.clf()
                plt.imshow(
                    (
                        (img_np.T - np.min(img_np))
                        / (np.max(img_np) - np.min(img_np) + 1e-8)
                        * 255
                    ).astype(np.uint8),
                    cmap="gray",
                )
                plt.pause(0.0001)
            else:
                # if simulation ever returns RGB, show it directly
                img = self.us_img_tensor[:first_n]  # (N,H,W,C)
                img = img.detach().cpu()
                img = img.permute(0, 2, 1, 3).reshape((-1, self.img_size[1], 3)).numpy()
                plt.figure(3, figsize=(first_n * 2, 3))
                plt.clf()
                plt.imshow(np.clip(img, 0.0, 1.0))
                plt.pause(0.0001)

        if key == "LABEL_RGB":
            # Visualize the semantic RGB label image (supervisor request)
            if self.us_label_rgb_tensor is None:
                return

            rgb = self.us_label_rgb_tensor[:first_n]  # (N,H,W,3) in [0,1]
            rgb = rgb.detach().cpu().permute(0, 2, 1, 3)  # match your orientation
            rgb = rgb.reshape((-1, self.img_size[1], 3)).numpy()

            plt.figure(5, figsize=(first_n * 2, 3))
            plt.clf()
            #plt.imshow(np.clip(rgb, 0.0, 1.0))
            plt.imshow(np.clip(rgb, 0.0, 1.0), interpolation="nearest")
            plt.title("Convex Label RGB (Semantic)")
            plt.pause(0.0001)

