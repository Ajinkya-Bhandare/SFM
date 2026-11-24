import gtsam
import numpy as np
from collections import defaultdict

def build_gtsam_graph_for_calibration(landmarks, poses, K, max_registerations_root, calib_sigmas):
    """
    Build a GTSAM factor graph for bundle adjustment with a optimization for camera as well as landmarks.

    Parameters:
    - landmarks: List of landmark objects, each containing position and keypoints.
    - poses: Dictionary mapping image IDs to their corresponding poses (R, t).
    - K: Camera intrinsic matrix.
    - max_registerations_root: The index of the root camera pose to be fixed.
    - calib_sigmas: Standard deviations for the calibration parameters.

    Returns:
    - graph: The constructed GTSAM NonlinearFactorGraph.
    - initial_estimate: The initial estimate of the variables in the graph.
        """
    # 1. Initialize an empty Nonlinear Factor Graph
    graph = gtsam.NonlinearFactorGraph()
    initial_estimate = gtsam.Values()
    base_noise = gtsam.noiseModel.Isotropic.Sigma(2, 1.0)
    huber_kernel = gtsam.noiseModel.mEstimator.Huber.Create(1.345)
    robust_noise = gtsam.noiseModel.Robust.Create(huber_kernel, base_noise)

    # 3. Define the graph Keys using Symbols
    calib_key = gtsam.symbol('K', 0)      # Shared Camera Matrix (K) Variable
    initial_calib = gtsam.Cal3_S2(
        K[0, 0],  # fx
        K[1, 1],  # fy
        0.0,      # skew
        K[0, 2],  # cx
        K[1, 2]   # cy
    )

    calib_prior_noise = gtsam.noiseModel.Diagonal.Sigmas(
        calib_sigmas
    )
    graph.add(gtsam.PriorFactorCal3_S2(calib_key, initial_calib, calib_prior_noise))

    graph.add(gtsam.PriorFactorPose3(gtsam.symbol('x', max_registerations_root), gtsam.Pose3(), gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))  # Fix the first camera pose
    initial_estimate.insert(calib_key, initial_calib)  # Insert the initial calibration into the estimate
    camera_keys = set()

    for i, track in enumerate(landmarks):

        landmark_key = gtsam.symbol('l', i)  # Unique landmark key for each track
        if track.position is None:
            continue 
        else:
            x,y,z = track.position
            initial_estimate.insert(landmark_key, gtsam.Point3(x, y, z))  # Initial guess for landmark position

        for img_id, keypt in track.keypoints.items():
            camera_key = gtsam.symbol('x', img_id)  # Camera pose key for the image

            graph.add(gtsam.GeneralSFMFactor2Cal3_S2(
                gtsam.Point2(keypt[0], keypt[1]),      # Measurement
                robust_noise,                          # Noise model for the measurement
                camera_key,                            # Camera pose key
                landmark_key,                          # Landmark key
                calib_key,                             # Shared camera calibration key
            ))

            try:
                pose = poses.get(img_id)  # Default to identity if not found
                R, t = pose
                R,t = R.T, -R.T @ t
                gtsam_pose = gtsam.Pose3(gtsam.Rot3(R), gtsam.Point3(t.flatten()))
            except Exception as e:
                print(f"Warning: Could not find pose for image {img_id}. Using identity. Error: {e}")
                gtsam_pose = gtsam.Pose3()  # Identity pose
            if camera_key not in camera_keys:
                initial_estimate.insert(camera_key, gtsam_pose)  # Initial guess for camera pose
                camera_keys.add(camera_key)

    return graph, initial_estimate

# 1. Initialize an empty Nonlinear Factor Graph
def build_gtsam_graph_precalibrated(landmarks, poses, K, max_registerations_root):
    """
    Build a GTSAM factor graph for bundle adjustment with a precalibrated camera.
    
    Args:
        landmarks: List of landmark objects.
        poses: Dictionary of camera poses.
        K: Camera intrinsic matrix.
        max_registerations_root: Index of the root image for registration.
        calib_sigmas: Array of standard deviations for the camera calibration.

    Returns:
        graph: The constructed GTSAM factor graph.
        initial_estimate: The initial estimate for the factor graph.
    """
    graph = gtsam.NonlinearFactorGraph()
    initial_estimate = gtsam.Values()
    base_noise = gtsam.noiseModel.Isotropic.Sigma(2, 1.0)

    # 3. Define the graph Keys using Symbols
    calib_key = gtsam.symbol('K', 0)      # Shared Camera Matrix (K) Variable
    initial_calib = gtsam.Cal3_S2(
        K[0, 0],  # fx
        K[1, 1],  # fy
        0.0,      # skew
        K[0, 2],  # cx
        K[1, 2]   # cy
    )

    # calib_prior_noise = gtsam.noiseModel.Diagonal.Sigmas(
    #     calib_sigmas
    # )
    # graph.add(gtsam.PriorFactorCal3_S2(calib_key, initial_calib, calib_prior_noise))

    graph.add(gtsam.PriorFactorPose3(gtsam.symbol('x', max_registerations_root), gtsam.Pose3(), gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))  # Fix the first camera pose
    initial_estimate.insert(calib_key, initial_calib)  # Insert the initial calibration into the estimate
    camera_keys = set()

    for i, track in enumerate(landmarks):

        landmark_key = gtsam.symbol('l', i)  # Unique landmark key for each track
        if track.position is None:
            continue 
        else:
            x,y,z = track.position
            initial_estimate.insert(landmark_key, gtsam.Point3(x, y, z))  # Initial guess for landmark position

        for img_id, keypt in track.keypoints.items():
            camera_key = gtsam.symbol('x', img_id)  # Camera pose key for the image

            graph.add(gtsam.GenericProjectionFactorCal3_S2(
                gtsam.Point2(keypt[0], keypt[1]),  # Measurement
                base_noise,   # Noise model
                camera_key,          # Camera pose key
                landmark_key,        # Landmark key
                initial_calib,       # Shared camera calibration key
            ))

            try:
                pose = poses.get(img_id)  # Default to identity if not found
                R, t = pose
                R,t = R.T, -R.T @ t
                gtsam_pose = gtsam.Pose3(gtsam.Rot3(R), gtsam.Point3(t.flatten()))
            except Exception as e:
                print(f"Warning: Could not find pose for image {img_id}. Using identity. Error: {e}")
                gtsam_pose = gtsam.Pose3()  # Identity pose
            if camera_key not in camera_keys:
                initial_estimate.insert(camera_key, gtsam_pose)  # Initial guess for camera pose
                camera_keys.add(camera_key)

    return graph, initial_estimate

def filter_graph(graph, initial_estimate, calib_prior_noise, first_camera_prior):
    calib_key = gtsam.symbol('K', 0)      # Shared Camera Matrix (K) Variable

    initial_calib = initial_estimate.atCal3_S2(calib_key)
    new_graph = gtsam.NonlinearFactorGraph()
    new_graph.add(gtsam.PriorFactorCal3_S2(calib_key, initial_calib, calib_prior_noise))
    new_graph.add(gtsam.PriorFactorPose3(gtsam.symbol('x', first_camera_prior), gtsam.Pose3(), gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))  # Fix the first camera pose

    new_initial_estimate = gtsam.Values()
    new_initial_estimate.insert(calib_key, initial_calib)  # Insert the initial calibration into the estimate

    depths_by_camera = defaultdict(list)
    behind_by_camera = defaultdict(list)

    for i in range(graph.size()):
        factor = graph.at(i)

        # Get factor keys
        keys = list(factor.keys())

        camera_key = None
        landmark_key = None

        for key in keys:
            symbol = gtsam.Symbol(key)
            c = symbol.chr()

            if c == ord('x'):
                camera_key = key
            elif c == ord('l'):
                landmark_key = key

        if camera_key is None or landmark_key is None:
            continue

        try:
            pose = initial_estimate.atPose3(camera_key)
            point = initial_estimate.atPoint3(landmark_key)

            # Transform world landmark into camera coordinates
            point_camera = pose.transformTo(point)

            depth = float(point_camera[2])

            camera_id = gtsam.Symbol(camera_key).index()

            depths_by_camera[camera_id].append(depth)


            if depth <= 0:
                behind_by_camera[camera_id].append(
                    gtsam.Symbol(landmark_key).index()
                )
            else:
                try:
                    new_initial_estimate.insert(camera_key, pose)
                except Exception as e:
                    pass
                    # print(f"Warning: Could not insert camera pose for key {camera_key}. Error: {e}")
                try:
                    new_initial_estimate.insert(landmark_key, point)
                except Exception as e:
                    pass
                    # print(f"Warning: Could not insert landmark point for key {landmark_key}. Error: {e}")
                new_graph.add(factor)
        except Exception as e:
            print("Error at factor", i, e)

    print("\nDepth statistics per camera:")
    for cid in sorted(depths_by_camera):
        depths = np.array(depths_by_camera[cid])

        print(
            f"Camera {cid:3d}: "
            f"Total={len(depths):5d}, "
            f"Behind={np.sum(depths <= 0):5d}, "
            f"Behind %={100*np.mean(depths <= 0):6.2f}%, "
            f"Min depth={depths.min():.3f}, "
            f"Median depth={np.median(depths):.3f}"
        )

    return new_graph, new_initial_estimate, behind_by_camera